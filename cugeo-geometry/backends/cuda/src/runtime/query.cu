// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "query_internal.h"
#include "cugeo/geometry/cuda/device_arena.hpp"
#include "../primitives/bridge.h"
#include "../preparation/group_dictionary.cuh"
#include "../preparation/group_order.cuh"
#include "../preparation/device_input.h"
#include "../preparation/radix_range.cuh"
#include "../preparation/xy_projection_kernel.cuh"
#include "../preparation/metadata.cuh"
#include "../preparation/point_region_y_directory.cuh"
#include "../preparation/point_region_y_key.h"
#include "../preparation/point_region_y_policy.h"
#include "../preparation/point_region_coverage.cuh"
#include "../preparation/region_bounds.cuh"
#include "../geometry/predicate.cuh"
#include "../geometry/zones_view.h"
#include "../geometry/region_layout.h"
#include "../geometry/profile_bounds.cuh"
#include "../geometry/tree_bounds.cuh"
#include "../geometry/hilbert_code.h"
#include "../fragments/prepared_view.h"
#include "../fragments/consumers.cuh"
#include "../fragments/count_bound.h"
#include "../fragments/persistent_lanes.cuh"
#include "../device/warp_aggregate.cuh"
#include "../device/region_pair_facts.h"
#include <climits>
#include <cfloat>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <map>
#include <mutex>
#include <string>

using sx::add;
using sx::mul;
using sx::check;
using sx::Failure;
using sx::layout_bytes;
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::ZonesView;
using cugeo_geometry_cuda::geometry::region_view;
using cugeo_geometry_cuda::geometry::xy;
using cugeo_geometry_cuda::runtime::RunContext;
using cugeo_geometry_cuda::runtime::RunScope;
using cugeo_geometry_cuda::runtime::Drain;
using cugeo_geometry_cuda::runtime::run;
using cugeo_geometry_cuda::runtime::run_stream;
using cugeo_geometry_cuda::runtime::cancelled;
using cugeo_geometry_cuda::runtime::upload;
using cugeo_geometry_cuda::runtime::download;
using cugeo_geometry_cuda::runtime::point_region_y_minimum_part_edges;
using cugeo_geometry_cuda::runtime::coverage_cells_per_vertex;
using cugeo_geometry_cuda::runtime::reserve;
using cugeo_geometry_cuda::runtime::power2;
using cugeo_geometry_cuda::runtime::observe;
using cugeo_geometry_cuda::runtime::runtime_free_bytes;
using cugeo_geometry_cuda::runtime::allocation_room;
using cugeo_geometry_cuda::runtime::region_bounds_bytes;
using cugeo_geometry_cuda::runtime::box_facts_bytes;
using cugeo_geometry_cuda::runtime::coverage_scan_bytes;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
namespace cugeo_geometry_cuda::runtime {
thread_local RunContext* run=nullptr;
cudaStream_t run_stream() { return run ? run->stream : nullptr; }
void cancelled() { if (run && run->cancel && run->cancel->requested.load()) throw Failure(7,"query cancelled"); }
thread_local uint64_t point_region_y_minimum_part_edges=cugeo_geometry_cuda::preparation::point_region_y::minimum_indexed_part_edges;
thread_local double coverage_cells_per_vertex=4.;
}
namespace {
std::mutex mutex_registry;
std::map<int,std::unique_ptr<std::recursive_mutex>> device_mutexes;
thread_local int selected_device=0;
thread_local bool independent_sdk=false;
// The calling SDK context's host allocator, if it has one: every arena then
// comes from it instead of a VMM mapping.
thread_local sx::DeviceAllocator* selected_allocator=nullptr;
// Set while the SDK provider's Buffer allocates: it has admitted the owned
// budget and, for VMM, free memory, and keeps only retained_bytes.
thread_local bool caller_sampled=false;
int runtime_device() { return selected_device; }
uint64_t runtime_granularity() {
    return selected_allocator ? sx::DeviceAllocator::alignment : sx::DeviceArena::granularity(runtime_device());
}
}
namespace cugeo_geometry_cuda::runtime {
void reserve(sx::DeviceArena& arena,uint64_t bytes,uint64_t cap) {
    arena.reserve(bytes,cap,runtime_device(),selected_allocator);
}
thread_local const FreeMemorySources* free_memory_sources=&real_free_memory_sources();
uint64_t runtime_free_bytes() {
    if (selected_allocator) return UINT64_MAX;
    FreeMemory memory; check(read_free_memory(memory,*free_memory_sources)); return memory.allocatable;
}
}
namespace {
std::recursive_mutex& device_mutex() {
    std::lock_guard<std::mutex> lock(mutex_registry);
    auto& entry=device_mutexes[runtime_device()];
    if (!entry) entry=std::make_unique<std::recursive_mutex>();
    return *entry;
}
using Admission=std::unique_lock<std::recursive_mutex>;
thread_local std::string last_error;
thread_local uint64_t primitive_calls=0,primitive_scratch_bytes=0;
void clear(void* p,uint64_t bytes) { cancelled(); check(cudaMemsetAsync(p,0,bytes,run_stream())); }
unsigned blocks(uint64_t n) { return static_cast<unsigned>(std::min<uint64_t>(256,(n+127)/128)); }
}
namespace cugeo_geometry_cuda::runtime {
uint64_t power2(uint64_t n) {
    uint64_t p=1;
    while (p<n) { if (p>UINT64_MAX/2) throw Failure(2,"index size overflow"); p*=2; }
    return p;
}
}
namespace {
void assured(const cugeo_geometry_cuda_rt_identity& i) {
    if (i.srid_mode>1 || (i.srid_mode==1 && i.srid!=0))
        throw Failure(1,"invalid SRID label mode");
    if (i.assurance>2 || (i.assurance==1 && (i.hi!=i.assurance_hi || i.lo!=i.assurance_lo)))
        throw Failure(1,"invalid assurance tag or VALID bound to another version");
}
using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::empty_box;
using cugeo_geometry_cuda::geometry::present;
using cugeo_geometry_cuda::geometry::merge;
using cugeo_geometry_cuda::geometry::profile_down;
using cugeo_geometry_cuda::geometry::profile_up;
using cugeo_geometry_cuda::geometry::point_box;
using cugeo_geometry_cuda::geometry::overlaps;
using cugeo_geometry_cuda::geometry::EdgeBounds;
using cugeo_geometry_cuda::geometry::edge_block_size;
#include "query_kernels.cuh"
void local_check() {
    cudaFuncAttributes a{};
    #define CHECK_KERNEL(k) check(cudaFuncGetAttributes(&a,k)); if (a.localSizeBytes) throw Failure(3,"unbudgeted kernel local memory")
    CHECK_KERNEL(validate_offsets); CHECK_KERNEL(validate_geometry); CHECK_KERNEL(validate_points);
    CHECK_KERNEL(index_keys); CHECK_KERNEL(id_keys); CHECK_KERNEL(validity_keys);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::singleton_group);
    cugeo_geometry_cuda::preparation::region_bounds_kernels([&](auto kernel) { CHECK_KERNEL(kernel); });
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::increasing_groups);
    CHECK_KERNEL(edge_bounds); CHECK_KERNEL(edge_superbounds); CHECK_KERNEL(box_superbounds); CHECK_KERNEL(cugeo_geometry_cuda::preparation::project_xy_bits); CHECK_KERNEL(cugeo_geometry_cuda::preparation::metadata::materialize);
    CHECK_KERNEL(cugeo_geometry_cuda_group_dictionary::encode); CHECK_KERNEL(cugeo_geometry_cuda_group_dictionary::encode_verified);
    CHECK_KERNEL(run_heads); CHECK_KERNEL(scatter_groups); CHECK_KERNEL(pad_order); CHECK_KERNEL(parents); CHECK_KERNEL(start_points);
    CHECK_KERNEL((match_step<false,false>)); CHECK_KERNEL((match_step<true,false>));
    CHECK_KERNEL((match_step<false,true>)); CHECK_KERNEL((match_step<true,true>)); CHECK_KERNEL(assemble);
    CHECK_KERNEL(start_pairs); CHECK_KERNEL(pairs_step<false>); CHECK_KERNEL(pairs_step<true>);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_y::assign_part_bins);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_y::count_memberships);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_y::directory_totals);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_y::scatter_memberships);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_y::decode_membership_keys);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_coverage::place);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_coverage::mark);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_coverage::classify);
    CHECK_KERNEL(cugeo_geometry_cuda::preparation::point_region_coverage::finalize);
    #undef CHECK_KERNEL
}
// Submission bookkeeping shared by custom kernel launches and CUB calls.
void submitted() {
    if (run && run->cancel) run->cancel->submissions.fetch_add(1);
    cancelled();
}
// A directly submitted custom kernel: counted as a launch.
void launched(cugeo_geometry_cuda_rt_query_stats& s) {
    check(cudaGetLastError()); ++s.launches;
    submitted();
}
// A CUB call, which may launch several kernels: counted as one primitive call
// and never as a launch.
void cub_submitted(uint64_t scratch_bytes) {
    check(cudaGetLastError());
    ++primitive_calls; primitive_scratch_bytes=std::max(primitive_scratch_bytes,scratch_bytes);
    submitted();
}
cugeo_geometry_cuda_primitive_context primitive_context() {
    cugeo_geometry_cuda_primitive_context c{sizeof(c),CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER,0,0,nullptr,run_stream()};
    check(cudaGetDevice(&c.device)); check(cuCtxGetCurrent(reinterpret_cast<CUcontext*>(&c.context))); return c;
}
cugeo_geometry_cuda_primitive_request primitive_request(uint32_t operation,uint64_t count,uint32_t end_bit=0) {
    cugeo_geometry_cuda_primitive_request r{}; r.struct_size=sizeof(r); r.operation=operation; r.count=count; r.end_bit=end_bit; return r;
}
void primitive_check(int status) {
    if (status) throw Failure(status==CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY ? 2 : 3,"private CCCL primitive contract or CUDA submission failed");
}
uint64_t primitive_bytes(const cugeo_geometry_cuda_primitive_context& c,uint32_t operation,uint64_t count,uint32_t end_bit=0) {
    const auto r=primitive_request(operation,count,end_bit); cugeo_geometry_cuda_primitive_requirements required{};
    primitive_check(cugeo_geometry_cuda_primitive_query(&c,&r,&required)); return required.scratch_bytes;
}
uint32_t primitive_execute(const cugeo_geometry_cuda_primitive_context& c,const cugeo_geometry_cuda_primitive_request& r,cugeo_geometry_cuda_primitive_span scratch) {
    uint32_t selector=0;
    cancelled(); primitive_check(cugeo_geometry_cuda_primitive_execute(&c,&r,scratch,&selector));
    cub_submitted(scratch.bytes);
    return selector;
}
// Direct CUB submissions from this translation unit. Scratch is queried with
// a null workspace before admission and charged like bridge primitives.
void cub_query(cudaError_t status) {
    if (status) throw Failure(3,"CUB scratch query failed");
}
}
namespace cugeo_geometry_cuda::runtime {
uint64_t region_bounds_bytes(const RegionView& z,bool part_bounds_kept) {
    return cugeo_geometry_cuda::preparation::region_bounds_scratch_bytes(z,part_bounds_kept);
}
uint64_t box_facts_bytes(uint64_t rows) {
    if (!rows) return 0;
    cugeo_geometry_cuda_prepared_view view{}; view.regions.rows=rows;
    size_t bytes=0;
    cub_query(cugeo_geometry_cuda::region_pair::box_facts(view,0,rows,nullptr,nullptr,bytes,nullptr));
    return bytes;
}
}
namespace {
// Row boxes, and part boxes unless `parts` is null.
void region_bounds(const RegionView& z,Box* rows,Box* parts,cugeo_geometry_cuda_primitive_span scratch,cugeo_geometry_cuda_rt_query_stats& stats) {
    if (scratch.bytes<cugeo_geometry_cuda::runtime::region_bounds_bytes(z,parts!=nullptr)) throw Failure(3,"bounds scratch below its size");
    cancelled();
    check(cugeo_geometry_cuda::preparation::region_bounds(scratch.data,z,rows,parts,run_stream(),[&] { launched(stats); }));
}
uint32_t radix(const cugeo_geometry_cuda_primitive_context& c,uint64_t count,uint64_t* keys_in,uint64_t* keys_out,
           uint64_t* rows_in,uint64_t* rows_out,cugeo_geometry_cuda_primitive_span scratch,uint32_t bits=64,uint32_t begin_bit=0) {
    auto r=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,count,bits);
    r.begin_bit=begin_bit;
    r.input={keys_in,mul(count,8)}; r.output={keys_out,mul(count,8)};
    r.values_input={rows_in,mul(count,8)}; r.values_output={rows_out,mul(count,8)};
    return primitive_execute(c,r,scratch);
}
uint32_t radix_keys(const cugeo_geometry_cuda_primitive_context& c,uint64_t count,
                    uint64_t* keys_in,uint64_t* keys_out,
                    cugeo_geometry_cuda_primitive_span scratch,uint32_t bits) {
    auto r=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,count,bits);
    r.input={keys_in,mul(count,8)}; r.output={keys_out,mul(count,8)};
    return primitive_execute(c,r,scratch);
}
void device_copy(void* output,const void* input,uint64_t bytes) {
    cancelled(); check(cudaMemcpyAsync(output,input,bytes,cudaMemcpyDeviceToDevice,run_stream()));
    if (run) run->d2d_bytes=add(run->d2d_bytes,bytes);
}
// Room for this operation's new allocations. A private memory cap bounds only
// the caller's own device memory: the prepared session an execution extends
// (session_bytes) plus what this operation allocates. Device-wide residency,
// including other processes, is recorded as telemetry and never refuses work;
// only the caller's cap or free memory does. SDK callers pass their remaining
// owned budget, which already charges any session, so session_bytes is ignored.
// entry() makes the device current and proves the cap covers the session,
// without a device query: an operation samples once, in usable() under its
// admission lock, so that sample and its reservation stay coherent.
uint64_t entry(uint64_t cap,uint64_t session_bytes=0) {
    check(cudaSetDevice(runtime_device())); local_check();
    const uint64_t owned=independent_sdk ? 0 : session_bytes;
    if (cap<owned) throw Failure(2,"memory cap below the prepared session's retained bytes");
    return cap-owned;
}
}
namespace cugeo_geometry_cuda::runtime {
uint64_t allocation_room(uint64_t cap,cugeo_geometry_cuda_rt_query_stats& s) {
    DriverMemory memory; check(read_driver_memory(memory,*free_memory_sources));
    s.runtime_baseline=memory.residency(); s.observed_peak=memory.residency();
    const auto gran=runtime_granularity();
    // The runtime holds no page-locked block of its own. An SDK caller frees
    // its free mirror blocks before free memory sizes private work; where
    // its budget binds instead, the cap already excludes them.
    const auto room=std::min<uint64_t>(cap,selected_allocator ? UINT64_MAX : allocatable_memory(memory,0,*free_memory_sources).allocatable);
    return room-room%gran;
}
}
namespace {
uint64_t usable(uint64_t cap,cugeo_geometry_cuda_rt_query_stats& s,uint64_t session_bytes=0) {
    return allocation_room(entry(cap,session_bytes),s);
}
}
namespace cugeo_geometry_cuda::runtime {
void observe(cugeo_geometry_cuda_rt_query_stats& s) {
    DriverMemory memory; check(read_driver_memory(memory,*free_memory_sources));
    s.observed_peak=std::max<uint64_t>(s.observed_peak,memory.residency());
    // Residency is device-wide diagnostic telemetry: another process or a
    // lazy CUDA runtime allocation cannot be attributed to this operation.
    // Admission already proves every physical arena reservation against the
    // entry snapshot and memory cap, so an observed sample is never a failure.
}
}
namespace {
template<class F> int guarded(cugeo_geometry_cuda_rt_query_stats* stats,F f) {
    Admission lock(device_mutex(),std::defer_lock); if (!independent_sdk) lock.lock(); last_error.clear();
    if (!stats) { last_error="missing stats"; return 1; }
    *stats={}; primitive_calls=0; primitive_scratch_bytes=0;
    try { cancelled(); f(); return 0; } catch (const Failure& e) { last_error=e.what(); return e.code; }
    catch (const std::bad_alloc& e) { last_error=e.what(); return 10; }
    catch (const std::exception& e) { last_error=e.what(); return 3; }
}
}
namespace {
namespace ydir=cugeo_geometry_cuda::preparation::point_region_y;
// Builds one density tier of the per-part Y directory. Returns true once the
// directory is published. On decline, *retry_coarser tells the caller whether
// a coarser tier (fewer bins and slots) can still succeed.
bool prepare_point_region_y_tier(
    cugeo_geometry_cuda_rt_query_session* session,cugeo_geometry_cuda_rt_query_stats& stats,
    const cugeo_geometry_cuda_primitive_context& pc,uint32_t edges_per_bin,
    uint32_t* decline_reason,bool* retry_coarser) {
    const auto& regions=session->z;
    *retry_coarser=true;
    const auto parts=regions.parts;
    // No part owns more directed edges than the whole input, so every slot
    // bound and every membership count below stays inside uint64.
    const auto slot_bound=std::max<uint64_t>(1,ydir::maximum_slots(regions.vertices,edges_per_bin));
    if (regions.vertices>UINT64_MAX/ydir::maximum_part_bins) {
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryShape;
        *retry_coarser=false;
        return false;
    }
    const auto gran=runtime_granularity();
    const auto base=session->arena.physical_bytes();
    if (base>session->preparation_capacity) { *retry_coarser=false; return false; }
    uint64_t scan_bytes=0;
    try {
        scan_bytes=std::max(primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,parts),
                            primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,slot_bound));
    } catch (const Failure& failure) {
        if (failure.code!=2) throw;
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity;
        return false;
    }
    size_t range_bytes=0;
    check(ydir::part_y_ranges(nullptr,range_bytes,regions,nullptr,nullptr));
    const auto workspace_bytes=std::max<uint64_t>(scan_bytes,range_bytes);
    const auto preliminary_bytes=layout_bytes({
        mul(parts,sizeof(ydir::YRange)),mul(parts,8),mul(parts,8),mul(parts,4),
        mul(parts,8),mul(parts,8),mul(slot_bound,8),mul(slot_bound,8),
        8*ydir::total_count,workspace_bytes});
    const auto preliminary_physical=sx::round_up(preliminary_bytes,gran);
    if (preliminary_physical>session->preparation_capacity-base || preliminary_physical>runtime_free_bytes()) {
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity;
        return false;
    }

    // Every owner is declared before this drain. On cancellation or a launch
    // failure it retires all directory work before any VMM mapping is released.
    sx::DeviceArena preliminary,persistent,sorting;
    Drain directory_drain;
    try { reserve(preliminary,preliminary_bytes,preliminary_physical); }
    catch (const Failure& failure) {
        if (failure.code!=2) throw;
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryAllocation;
        return false;
    }
    stats.scratch_bytes=std::max(stats.scratch_bytes,preliminary_physical);
    stats.planned_peak=std::max(stats.planned_peak,
        add(stats.runtime_baseline,add(base,preliminary_physical)));
    auto temporary=preliminary.allocate_view(preliminary_physical);
    auto* ranges=temporary.allocate<ydir::YRange>(parts);
    auto* part_ymin=temporary.allocate<double>(parts);
    auto* part_ymax=temporary.allocate<double>(parts);
    auto* part_bins=temporary.allocate<uint32_t>(parts);
    auto* bins64=temporary.allocate<uint64_t>(parts);
    auto* part_slots=temporary.allocate<uint64_t>(parts);
    auto* counts=temporary.allocate<uint64_t>(slot_bound);
    auto* offsets=temporary.allocate<uint64_t>(slot_bound);
    auto* totals=temporary.allocate<uint64_t>(ydir::total_count);
    const cugeo_geometry_cuda_primitive_span workspace{
        temporary.allocate<uint8_t>(workspace_bytes),workspace_bytes};
    {
        size_t bytes=workspace.bytes; cancelled();
        check(ydir::part_y_ranges(workspace.data,bytes,regions,ranges,run_stream()));
        cub_submitted(bytes);
    }
    clear(totals,8*ydir::total_count);
    cancelled(); ydir::assign_part_bins<<<blocks(parts),128,0,run_stream()>>>(
        regions,ranges,edges_per_bin,part_ymin,part_ymax,part_bins,bins64,totals,
        point_region_y_minimum_part_edges);
    launched(stats);
    auto part_scan=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,parts);
    part_scan.input={bins64,mul(parts,8)}; part_scan.output={part_slots,mul(parts,8)};
    primitive_execute(pc,part_scan,workspace);
    clear(counts,mul(slot_bound,8));
    cancelled(); ydir::count_memberships<<<ydir::membership_blocks(regions.vertices),128,0,run_stream()>>>(
        regions,part_ymin,part_ymax,part_bins,part_slots,counts);
    launched(stats);
    auto slot_scan=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,slot_bound);
    slot_scan.input={counts,mul(slot_bound,8)}; slot_scan.output={offsets,mul(slot_bound,8)};
    primitive_execute(pc,slot_scan,workspace);
    cancelled(); ydir::directory_totals<<<1,1,0,run_stream()>>>(
        part_bins,part_slots,parts,counts,offsets,totals);
    launched(stats);
    uint64_t totals_host[ydir::total_count]{};
    download(totals_host,totals,ydir::total_count,stats,true);
    const auto slots=totals_host[ydir::total_slots],memberships=totals_host[ydir::total_memberships];
    // No part reaches the minimum bin count at this density; coarser tiers
    // assign even fewer bins, so the whole input keeps fixed ranges.
    if (!slots || !memberships) {
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryShape;
        *retry_coarser=false;
        return false;
    }
    if (slots>slot_bound || memberships>mul(regions.vertices,uint64_t(ydir::maximum_part_bins)))
        throw Failure(3,"part Y-directory totals exceed their proven bounds");
    const auto key_layout=
        cugeo_geometry_cuda::preparation::point_region_y::membership_key_layout(
            regions.vertices,slots);
    // Exact fallback owns domains that cannot be represented losslessly in a
    // single unsigned composite key. A coarser tier has fewer slots.
    if (!key_layout.valid || !key_layout.total_bits) {
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryShape;
        return false;
    }

    const auto persistent_bytes=layout_bytes({
        mul(parts,8),mul(parts,8),mul(parts,4),mul(parts,8),
        mul(add(slots,1),8),mul(memberships,8)});
    const auto persistent_physical=sx::round_up(persistent_bytes,gran);
    uint64_t radix_bytes=0;
    try { radix_bytes=primitive_bytes(
        pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64,memberships,
        key_layout.total_bits); }
    catch (const Failure& failure) {
        if (failure.code!=2) throw;
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity;
        return false;
    }
    const auto sorting_bytes=layout_bytes({
        mul(slots,8),mul(memberships,8),radix_bytes});
    const auto sorting_physical=sx::round_up(sorting_bytes,gran);
    const auto capacity=session->preparation_capacity-base;
    // Publication needs a copy-out overlap with preliminary metadata, then the
    // complete two-pass stable radix envelope. Both physical peaks are exact.
    // The retained directory also leaves most of the room to query execution.
    if (persistent_physical>capacity/ydir::retained_budget_divisor ||
        preliminary_physical>capacity-persistent_physical ||
        sorting_physical>capacity-persistent_physical) {
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity;
        return false;
    }
    if (persistent_physical>runtime_free_bytes()) {
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity;
        return false;
    }

    try { reserve(persistent,persistent_bytes,persistent_physical); }
    catch (const Failure& failure) {
        if (failure.code!=2) throw;
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryAllocation;
        return false;
    }
    stats.planned_peak=std::max(stats.planned_peak,
        add(stats.runtime_baseline,add(base,
            add(preliminary_physical,persistent_physical))));
    auto retained=persistent.allocate_view(persistent_physical);
    auto* retained_ymin=retained.allocate<double>(parts);
    auto* retained_ymax=retained.allocate<double>(parts);
    auto* retained_bins=retained.allocate<uint32_t>(parts);
    auto* retained_slots=retained.allocate<uint64_t>(parts);
    auto* retained_offsets=retained.allocate<uint64_t>(add(slots,1));
    auto* retained_entries=retained.allocate<uint64_t>(memberships);
    device_copy(retained_ymin,part_ymin,mul(parts,8));
    device_copy(retained_ymax,part_ymax,mul(parts,8));
    device_copy(retained_bins,part_bins,mul(parts,4));
    device_copy(retained_slots,part_slots,mul(parts,8));
    device_copy(retained_offsets,offsets,mul(slots,8));
    device_copy(retained_offsets+slots,totals+ydir::total_memberships,8);
    check(cudaStreamSynchronize(run_stream()));

    preliminary=sx::DeviceArena{};
    if (sorting_physical>runtime_free_bytes()) {
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity;
        return false;
    }
    try { reserve(sorting,sorting_bytes,sorting_physical); }
    catch (const Failure& failure) {
        if (failure.code!=2) throw;
        *decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryAllocation;
        return false;
    }
    stats.scratch_bytes=std::max(stats.scratch_bytes,sorting_physical);
    stats.planned_peak=std::max(stats.planned_peak,
        add(stats.runtime_baseline,add(base,
            add(persistent_physical,sorting_physical))));
    auto work=sorting.allocate_view(sorting_physical);
    auto* cursors=work.allocate<uint64_t>(slots);
    auto* alternate_keys=work.allocate<uint64_t>(memberships);
    const cugeo_geometry_cuda_primitive_span radix_workspace{
        work.allocate<uint8_t>(radix_bytes),radix_bytes};
    clear(cursors,mul(slots,8));
    cancelled(); ydir::scatter_memberships<<<
        ydir::membership_blocks(regions.vertices),128,0,run_stream()>>>(
            regions,retained_ymin,retained_ymax,retained_bins,retained_slots,
            retained_offsets,cursors,key_layout.edge_bits,retained_entries);
    launched(stats);
    const auto selected=radix_keys(
        pc,memberships,retained_entries,alternate_keys,radix_workspace,
        key_layout.total_bits);
    const auto* sorted=selected ? alternate_keys : retained_entries;
    cancelled(); ydir::decode_membership_keys<<<
        blocks(memberships),128,0,run_stream()>>>(
            sorted,memberships,key_layout.edge_mask,retained_entries);
    launched(stats);
    check(cudaStreamSynchronize(run_stream()));
    cancelled();

    session->point_region_y_arena=std::move(persistent);
    const auto directory_build_scratch=std::max(preliminary_physical,sorting_physical);
    auto& directory=session->point_region_y;
    directory.edges_per_bin=edges_per_bin;
    directory.bins=static_cast<uint32_t>(totals_host[ydir::total_maximum_bins]);
    directory.indexed_parts=totals_host[ydir::total_indexed_parts];
    directory.decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryAvailable;
    directory.slots=slots;
    directory.memberships=memberships;
    directory.persistent_bytes=session->point_region_y_arena.physical_bytes();
    directory.build_peak_bytes=add(session->point_region_y_arena.physical_bytes(),directory_build_scratch);
    directory.part_ymin=retained_ymin; directory.part_ymax=retained_ymax;
    directory.part_bins=retained_bins; directory.part_slots=retained_slots;
    directory.offsets=retained_offsets; directory.entries=retained_entries;
    stats.scratch_bytes=std::max(stats.scratch_bytes,directory_build_scratch);
    stats.planned_peak=std::max(stats.planned_peak,
        add(stats.runtime_baseline,add(base,
            add(persistent_physical,directory_build_scratch))));
    return true;
}

void prepare_point_region_y_directory(
    cugeo_geometry_cuda_rt_query_session* session,cugeo_geometry_cuda_rt_query_stats& stats,
    const cugeo_geometry_cuda_primitive_context& pc,uint64_t max_part_edges) {
    if (!session->z.parts || !session->z.vertices) {
        session->point_region_y.decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryEmpty;
        return;
    }
    // A directory part needs the admission floor and minimum_part_bins bins of
    // the finest density. Validation already proved the largest part's edge
    // count, so inputs of only smaller parts decline without any directory
    // allocation or launch.
    if (max_part_edges<std::max(point_region_y_minimum_part_edges,
                                ydir::minimum_part_edges(ydir::edges_per_bin_tiers.front()))) {
        session->point_region_y.decline_reason=cugeo_geometry_cuda::geometry::PointRegionYDirectoryShape;
        return;
    }
    uint32_t decline=cugeo_geometry_cuda::geometry::PointRegionYDirectoryCapacity;
    for (const auto edges_per_bin:ydir::edges_per_bin_tiers) {
        bool retry_coarser=true;
        if (prepare_point_region_y_tier(session,stats,pc,edges_per_bin,&decline,&retry_coarser)) return;
        if (!retry_coarser) break;
    }
    session->point_region_y.decline_reason=decline;
}

namespace coverage=cugeo_geometry_cuda::preparation::point_region_coverage;
// The sparsest coverage density admission builds; below it every Point walks
// edges.
constexpr double coverage_minimum_cells_per_vertex=1./64.;
unsigned coverage_blocks(uint64_t threads) {
    return static_cast<unsigned>(std::max<uint64_t>(1,std::min<uint64_t>(65535,(threads+127)/128)));
}
struct CoverageScratch {
    coverage::Totals* offsets=nullptr;
    uint32_t* flags=nullptr;
    unsigned long long* published=nullptr;
};
}
namespace cugeo_geometry_cuda::runtime {
uint64_t coverage_scan_bytes(const RegionView& z,double density) {
    if (!(density>0) || !z.rows) return 0;
    size_t bytes=0;
    cub_query(coverage::scan(nullptr,bytes,coverage::ShapeTotals{z,nullptr,density},z.rows,nullptr,nullptr));
    return bytes;
}
}
namespace {
// Builds the interior/exterior coverage of every polygonal row into slots
// reserved by admission (preparation/point_region_coverage.cuh). Rows that
// certify nothing publish an empty grid; with none certified the session
// publishes no coverage and the exact edge walk remains complete.
void build_point_region_coverage(cugeo_geometry_cuda_rt_query_session* session,double density,
                                 cugeo_geometry_cuda::geometry::CoverageGrid* grids,uint32_t* cells,
                                 uint64_t words_capacity,const CoverageScratch& t,
                                 cugeo_geometry_cuda_primitive_span workspace,cugeo_geometry_cuda_rt_query_stats& stats) {
    const auto& z=session->z;
    const auto rows=z.rows;
    size_t bytes=workspace.bytes; cancelled();
    check(coverage::scan(workspace.data,bytes,coverage::ShapeTotals{z,session->bounds,density},
                         rows,t.offsets,run_stream()));
    cub_submitted(coverage_scan_bytes(z,density));
    coverage::Totals totals{};
    download(&totals,t.offsets+rows,1,stats,true);
    const auto words=totals.words;
    if (words>words_capacity) throw Failure(3,"coverage words exceed their proven bound");
    if (!words) return;
    cancelled(); check(cudaMemsetAsync(cells,0xFF,mul(words,4),run_stream()));
    clear(t.published,8);
    cancelled(); coverage::place<<<coverage_blocks(rows),128,0,run_stream()>>>(
        z,session->bounds,density,t.offsets,grids,t.flags);
    launched(stats);
    cancelled(); coverage::mark<<<coverage_blocks(mul(totals.chunks,32)),128,0,run_stream()>>>(
        z,session->bounds,grids,cells,t.flags,t.offsets);
    launched(stats);
    cancelled(); coverage::classify<<<coverage_blocks(mul(totals.bands,32)),128,0,run_stream()>>>(
        z,session->bounds,grids,cells,t.flags,t.offsets,session->part_bounds,
        session->part_superblocks,session->edges,session->edge_superblocks);
    launched(stats);
    cancelled(); coverage::finalize<<<coverage_blocks(rows),128,0,run_stream()>>>(
        rows,grids,t.flags,t.published);
    launched(stats);
    unsigned long long published=0;
    download(&published,t.published,1,stats,true);
    if (!published) return;
    session->coverage={grids,cells};
    session->coverage_rows=published;
}
}
extern "C" const char* cugeo_geometry_cuda_rt_query_error() { return last_error.c_str(); }
extern "C" void* cugeo_geometry_cuda_cpp_runtime_allocator(void* allocator) {
    return std::exchange(selected_allocator,static_cast<sx::DeviceAllocator*>(allocator));
}
extern "C" int cugeo_geometry_cuda_cpp_runtime_presampled(int presampled) {
    return std::exchange(caller_sampled,presampled!=0);
}
extern "C" int cugeo_geometry_cuda_cpp_runtime_binding(int device,int independent,int* previous_device,int* previous_independent) {
    if (device<0 || (independent!=0 && independent!=1)) return 1;
    if (previous_device) *previous_device=selected_device;
    if (previous_independent) *previous_independent=independent_sdk;
    selected_device=device; independent_sdk=independent!=0; return 0;
}
extern "C" void cugeo_geometry_cuda_cpp_primitive_telemetry(uint64_t* calls,uint64_t* bytes) {
    if (calls) *calls=primitive_calls;
    if (bytes) *bytes=primitive_scratch_bytes;
}
extern "C" uint64_t cugeo_geometry_cuda_cpp_prepared_group_count(const cugeo_geometry_cuda_rt_query_session* session) {
    return session ? session->groups : 0;
}
extern "C" int cugeo_geometry_cuda_cpp_get_prepared_view(const cugeo_geometry_cuda_rt_query_session* s,cugeo_geometry_cuda_prepared_view* out) {
    if (!s || !out || out->struct_size!=sizeof(*out) || out->abi_version!=1) return 1;
    out->regions=s->z; out->tree_leaves=s->n; out->groups=s->groups;
    out->bounds=s->bounds; out->tree=s->tree; out->edges=s->edges; out->edge_superblocks=s->edge_superblocks;
    out->part_bounds=s->part_bounds;
    out->part_superblocks=s->part_superblocks;
    out->order=s->order; out->codes=s->codes;
    out->point_region_y=s->point_region_y;
    out->coverage=s->coverage;
    out->group_keys=s->group_keys; out->group_validity=s->group_valid; out->source_rows=s->source_rows;
    out->context=s->context; out->max_ring_edges=s->max_ring_edges; out->box_facts=s->box_facts; return 0;
}
extern "C" int cugeo_geometry_cuda_cpp_cancel_checkpoint(cugeo_geometry_cuda_rt_cancel_token* token) {
    if (!token) return 0;
    if (token->requested.load(std::memory_order_acquire)) return 1;
    token->submissions.fetch_add(1,std::memory_order_release); return 0;
}
extern "C" int cugeo_geometry_cuda_rt_prepare_zones(const cugeo_geometry_cuda_rt_zones* input,const cugeo_geometry_cuda_rt_options* options,cugeo_geometry_cuda_rt_query_session** output,cugeo_geometry_cuda_rt_query_stats* stats) {
    return guarded(stats,[&] {
        if (!input || !options || !output || !options->work_per_launch || !options->point_tile) throw Failure(1,"invalid descriptor");
        *output=nullptr; assured(input->identity);
        const auto& z=*input;
        if (z.identity.srid_mode==1 && z.rows && !z.row_srid) throw Failure(1,"missing per-value SRID labels");
        if (!z.row_parts || !z.part_rings || !z.ring_coordinates || (z.vertices && !z.coordinates)
            || (z.rows && (!z.states || !z.dimensions || !z.families || !z.ids || !z.id_valid))) throw Failure(1,"missing buffer");
        if (z.vertices>INT64_MAX) throw Failure(2,"preparation vertex extent exceeds the signed device range");
        const auto n=power2(std::max<uint64_t>(z.rows,1));
        const auto edge_blocks=add(z.vertices,edge_block_size-1)/edge_block_size;
        const auto edge_superblocks=(edge_blocks+31)/32;
        const auto part_superblocks=(z.parts+31)/32;
        // Public transport stays XY/Z/M; private prepared ownership keeps XY.
        // Device input can be projected but must never enter host recognition.
        const bool device_input=run && run->device_input;
        (void)mul(z.vertices,32);
        constexpr auto coordinate_slots=2u;
        const auto lineage_bytes=run && run->region_source_rows ? mul(z.rows,8) : 0;
        const auto source_family_bytes=z.source_families ? z.rows : 0;
        // Coverage grids (one per row) and their bounded cells are retained
        // index slots; their build scratch shares the preparation scratch.
        const auto coverage_words=[&](double density) {
            return coverage::words_bound(z.vertices,z.rows,density);
        };
        const auto retained_layout=[&](uint64_t coordinate_bytes,double density) {
            const bool covered=density>0 && z.rows;
            return layout_bytes({coordinate_bytes,mul(add(z.rows,1),8),mul(add(z.parts,1),8),mul(add(z.rings,1),8),z.rows,z.rows,z.rows,mul(z.rows,8),z.rows,lineage_bytes,source_family_bytes,mul(z.rows,sizeof(Box)),mul(n,sizeof(Box)),mul(n,8),mul(z.rows,8),z.rows,mul(z.rows,8),mul(edge_blocks,sizeof(EdgeBounds)),mul(edge_superblocks,sizeof(EdgeBounds)),mul(z.parts,sizeof(Box)),mul(part_superblocks,sizeof(Box)),
                                 z.rows ? uint64_t(sizeof(cugeo_geometry_cuda_region_pair_box_facts)) : uint64_t(0),
                                 covered ? mul(z.rows,sizeof(cugeo_geometry_cuda::geometry::CoverageGrid)) : uint64_t(0),
                                 covered ? mul(coverage_words(density),4) : uint64_t(0),
                                 z.identity.srid_mode==1 ? mul(z.rows,4) : uint64_t(0)});
        };
        entry(options->memory_cap);
        const auto pc=primitive_context();
        const auto temporary=z.rows>1 ? std::max({primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,z.rows,64),
            primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64,z.rows,1),
            primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,z.rows),
            primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64,z.rows)}) : 0;
        // Row and part bounds and the rows' facts run before any sort, so
        // they reuse the same workspace slice.
        const auto workspace_layout=[&](double density) {
            return std::max<uint64_t>({temporary,region_bounds_bytes(region_view(z),true),
                                       box_facts_bytes(z.rows),coverage_scan_bytes(region_view(z),density)});
        };
        // Both key/row double buffers are real: retained group keys/codes are
        // temporary inputs until scatter; two alternate buffers live in scratch.
        // Run heads and their in-place scan reuse the alternate key buffer.
        const auto scratch_layout=[&](double density) {
            const bool covered=density>0 && z.rows;
            return layout_bytes({mul(z.rows,8),mul(z.rows,8),16,16,workspace_layout(density),
                                 covered ? mul(add(z.rows,1),sizeof(coverage::Totals)) : uint64_t(0),
                                 covered ? mul(z.rows,4) : uint64_t(0),covered ? uint64_t(8) : uint64_t(0)});
        };
        Admission admission(device_mutex());
        const auto room=usable(options->memory_cap,*stats),gran=runtime_granularity();
        // The densest coverage that fits; none if even the sparsest does not.
        double density=coverage_cells_per_vertex>0 ? coverage_cells_per_vertex : 0.;
        uint64_t retained=0,original_retained=0,scratch_bytes=0,workspace_bytes=0,resident_physical=0,scratch_physical=0;
        for (;;) {
            retained=retained_layout(mul(z.vertices,coordinate_slots*8),density);
            original_retained=retained_layout(mul(z.vertices,32),density);
            workspace_bytes=workspace_layout(density); scratch_bytes=scratch_layout(density);
            resident_physical=sx::round_up(retained,gran); scratch_physical=sx::round_up(scratch_bytes,gran);
            if ((add(resident_physical,scratch_physical)<=room &&
                 coverage_words(density)<=cugeo_geometry_cuda::geometry::kCoverageMaximumWords) || density==0) break;
            density=density/2>=coverage_minimum_cells_per_vertex ? density/2 : 0.;
        }
        if (add(resident_physical,scratch_physical)>room) throw Failure(2,"retained input/index and build scratch exceed capacity");
        const auto combined_physical=add(resident_physical,scratch_physical);
        // Keeping the build tail must not exceed the previous retained owner.
        // The full combined owner is charged for the entire session lifetime.
        const bool joined=combined_physical<=sx::round_up(original_retained,gran);
        auto session=std::make_unique<cugeo_geometry_cuda_rt_query_session>(); sx::DeviceArena scratch_owner; Drain drain;
        session->preparation_capacity=room;
        reserve(session->arena,joined ? combined_physical : retained,joined ? combined_physical : resident_physical);
        if (!joined) reserve(scratch_owner,scratch_bytes,scratch_physical);
        auto payload=session->arena.allocate_view(resident_physical);
        auto scratch=joined ? session->arena.allocate_view(scratch_physical) : scratch_owner.allocate_view(scratch_physical);
        admission.unlock();
        stats->retained_bytes=session->arena.physical_bytes(); stats->scratch_bytes=joined ? 0 : scratch_physical;
        stats->planned_peak=add(stats->runtime_baseline,combined_physical);
        session->z=ZonesView(z); session->z.coordinate_stride=coordinate_slots; session->n=n;
        check(cuCtxGetCurrent(&session->context));
        auto& d=session->z;
        #define COPY(field,type,count) {auto* p=payload.allocate<type>(count); upload(p,z.field,count,*stats); d.field=p;}
        auto* coordinates=payload.allocate<double>(mul(z.vertices,2));
        if (device_input) {
            cugeo_geometry_cuda::preparation::project_device_xy(coordinates,z.coordinates,z.vertices,run_stream(),
                cancelled,[&] { launched(*stats); });
        } else {
            cugeo_geometry_cuda::preparation::project_host_xy(coordinates,z.coordinates,z.vertices,scratch.data(),scratch.size_bytes(),run_stream(),
                [&](double* to,const double* from,uint64_t count) { upload(to,from,count,*stats); },
                cancelled,[&] { launched(*stats); });
        }
        d.coordinates=coordinates;
        if (device_input) {
            COPY(row_parts,uint64_t,z.rows+1); COPY(part_rings,uint64_t,z.parts+1); COPY(ring_coordinates,uint64_t,z.rings+1);
            COPY(states,uint8_t,z.rows); COPY(families,uint8_t,z.rows); COPY(dimensions,uint8_t,z.rows);
        } else {
            d.row_parts=payload.allocate<uint64_t>(z.rows+1); d.part_rings=payload.allocate<uint64_t>(z.parts+1);
            d.ring_coordinates=payload.allocate<uint64_t>(z.rings+1);
            d.states=payload.allocate<uint8_t>(z.rows); d.families=payload.allocate<uint8_t>(z.rows); d.dimensions=payload.allocate<uint8_t>(z.rows);
            cugeo_geometry_cuda::preparation::metadata::upload(cugeo_geometry_cuda::preparation::metadata::spans(z,d),run_stream(),
                [&](void* to,const void* from,uint64_t bytes) { upload(static_cast<uint8_t*>(to),static_cast<const uint8_t*>(from),bytes,*stats); },
                cancelled,[&] { launched(*stats); });
        }
        COPY(ids,int64_t,z.rows); COPY(id_valid,uint8_t,z.rows);
        if (z.identity.srid_mode==1) { COPY(row_srid,int32_t,z.rows); }
        else d.row_srid=nullptr;
        if (run && run->region_source_rows) {
            session->source_rows=payload.allocate<uint64_t>(z.rows);
            upload(session->source_rows,run->region_source_rows,z.rows,*stats);
        }
        if (z.source_families) COPY(source_families,uint8_t,z.rows);
        #undef COPY
        session->bounds=payload.allocate<Box>(z.rows); session->tree=payload.allocate<Box>(n);
        session->order=payload.allocate<uint64_t>(n); session->group_keys=payload.allocate<int64_t>(z.rows);
        session->group_valid=payload.allocate<uint8_t>(z.rows); session->codes=payload.allocate<uint64_t>(z.rows);
        session->edges=payload.allocate<EdgeBounds>(edge_blocks);
        session->edge_superblocks=payload.allocate<EdgeBounds>(edge_superblocks);
        session->part_bounds=payload.allocate<Box>(z.parts);
        session->part_superblocks=payload.allocate<Box>(part_superblocks);
        auto* box_facts=z.rows ? payload.allocate<cugeo_geometry_cuda_region_pair_box_facts>(1) : nullptr;
        const bool covered=density>0 && z.rows;
        auto* coverage_grids=covered ? payload.allocate<cugeo_geometry_cuda::geometry::CoverageGrid>(z.rows) : nullptr;
        auto* coverage_cells=covered ? payload.allocate<uint32_t>(coverage_words(density)) : nullptr;
        auto* keys_a=reinterpret_cast<uint64_t*>(session->group_keys); auto* keys_b=scratch.allocate<uint64_t>(z.rows);
        auto* rows_a=session->codes; auto* rows_b=scratch.allocate<uint64_t>(z.rows);
        auto* group_count=scratch.allocate<cugeo_geometry_cuda_checked_sum>(1);
        // {error, rejected key-order proposal, largest part and ring edge
        // counts} share the twenty-four-byte validation read.
        auto* validation=scratch.allocate<unsigned long long>(3); auto* error=reinterpret_cast<int*>(validation);
        const cugeo_geometry_cuda_primitive_span workspace{scratch.allocate<uint8_t>(workspace_bytes),workspace_bytes};
        CoverageScratch coverage_scratch;
        if (covered) {
            coverage_scratch.offsets=scratch.allocate<coverage::Totals>(add(z.rows,1));
            coverage_scratch.flags=scratch.allocate<uint32_t>(z.rows);
            coverage_scratch.published=scratch.allocate<unsigned long long>(1);
        }
        clear(validation,24);
        const bool increasing_proposed=device_input && run->increasing_group_keys;
        auto* increasing_rejected=increasing_proposed ? error+1 : nullptr;
        auto begin=Clock::now();
        cancelled(); validate_offsets<<<blocks(std::max({z.rows,z.parts,z.rings})+1),128,0,run_stream()>>>(d,error); launched(*stats);
        cancelled(); validate_geometry<<<blocks(std::max<uint64_t>({z.rows,z.rings,z.vertices,1})),128,0,run_stream()>>>(d,error,true,validation+1,increasing_rejected,validation+2); launched(*stats);
        unsigned long long validated[3]{}; download(validated,validation,3,*stats,true); stats->validation_ms=elapsed(begin);
        const int failed=*reinterpret_cast<const int*>(validated);
        const uint64_t max_part_edges=validated[1];
        session->max_ring_edges=validated[2];
        if (failed&1) throw Failure(1,"invalid geometry buffers or ring encoding");
        if (failed) throw Failure(5,"a region index over rows with a non-finite X or Y is not supported");
        int rejected_order=0;
        std::memcpy(&rejected_order,reinterpret_cast<const uint8_t*>(validated)+sizeof(int),sizeof(int));
        const bool increasing_selected=increasing_proposed && !rejected_order;
        begin=Clock::now();
        if (edge_blocks) {
            cancelled(); edge_bounds<<<blocks(edge_blocks),128,0,run_stream()>>>(d,session->edges,edge_blocks); launched(*stats);
            cancelled(); edge_superbounds<<<blocks(edge_superblocks),128,0,run_stream()>>>(session->edges,edge_blocks,session->edge_superblocks,edge_superblocks); launched(*stats);
        }
        region_bounds(d,session->bounds,session->part_bounds,workspace,*stats);
        if (part_superblocks) {
            cancelled(); box_superbounds<<<blocks(part_superblocks),128,0,run_stream()>>>(session->part_bounds,z.parts,session->part_superblocks,part_superblocks); launched(*stats);
        }
        if (z.rows) {
            // The selector's facts of the present rows; their bounds are the
            // union of every row's box, as an absent or empty row's box is the
            // empty one, so they also give the leaf keys' domain.
            cugeo_geometry_cuda_prepared_view facts_view{}; facts_view.regions=d; facts_view.bounds=session->bounds;
            size_t facts_bytes=workspace.bytes; cancelled();
            check(cugeo_geometry_cuda::region_pair::box_facts(facts_view,0,z.rows,box_facts,workspace.data,
                facts_bytes,run_stream()));
            cub_submitted(facts_bytes);
            session->box_facts=box_facts;
            // Reduce only spatial keys. The full signed-ID fallback below keeps
            // its original 64-bit sort and scratch admission. This scalar shares
            // group-count storage before that later phase has any live contents.
            auto* variation=z.rows>=65536 ? reinterpret_cast<unsigned long long*>(group_count) : nullptr;
            if (variation) clear(variation,sizeof(*variation));
            cancelled(); index_keys<<<blocks(z.rows),128,0,run_stream()>>>(session->bounds,z.rows,box_facts,keys_a,session->order,variation); launched(*stats);
            cugeo_geometry_cuda_radix_range::Interval interval{0,64};
            if (variation) {
                unsigned long long bits=0; download(&bits,variation,1,*stats,true);
                interval=cugeo_geometry_cuda_radix_range::interval(bits);
            }
            // All-equal keys retain original row order without a sort. Otherwise
            // CUB's selector identifies the final owner after the bounded range.
            if (z.rows>1 && interval.end && radix(pc,z.rows,keys_a,keys_b,session->order,rows_b,workspace,interval.end,interval.begin))
                device_copy(session->order,rows_b,mul(z.rows,8));
        }
        if (z.rows<n) { cancelled(); pad_order<<<blocks(n-z.rows),128,0,run_stream()>>>(session->order,z.rows,n); launched(*stats); }
        for (auto base=n/2;base;base/=2) {
            cancelled(); parents<<<blocks(base),128,0,run_stream()>>>(session->tree,session->bounds,session->order,n,base); launched(*stats);
        }
        check(cudaStreamSynchronize(run_stream())); stats->index_ms=elapsed(begin);
        begin=Clock::now();
        bool dictionary_selected=false;
        if (z.rows>1 && increasing_selected) {
            int minimum_grid=0,threads=0;
            check(cudaOccupancyMaxPotentialBlockSize(&minimum_grid,&threads,
                cugeo_geometry_cuda::preparation::increasing_groups,0,0));
            uint64_t lanes=UINT64_MAX;
            check(static_cast<cudaError_t>(cugeo_geometry_cuda::fragments::fold_resident_lanes(
                cugeo_geometry_cuda::preparation::increasing_groups,unsigned(threads),&lanes)));
            const auto grid=static_cast<unsigned>(std::min<uint64_t>(
                (z.rows+unsigned(threads)-1)/unsigned(threads),lanes/unsigned(threads)));
            cancelled();
            cugeo_geometry_cuda::preparation::increasing_groups<<<grid,threads,0,run_stream()>>>(
                d.ids,z.rows,session->codes,session->group_keys,session->group_valid);
            launched(*stats);session->groups=z.rows;
        }
        if (z.rows==1) {
            cancelled();
            cugeo_geometry_cuda::preparation::singleton_group<<<1,1,0,run_stream()>>>(d,session->codes,session->group_keys,session->group_valid);
            launched(*stats); session->groups=1;
        }
        // Host sampling proposes a domain. SDK hints must additionally prove
        // every proposed member occurs in the uploaded device keys. A stale
        // superset must not publish unused groups. Raw device callers bypass.
        const auto* hint=device_input ? run->group_dictionary : nullptr;
        if (!increasing_selected && z.rows>=cugeo_geometry_cuda_group_dictionary::minimum_rows && (!device_input || hint)) {
            cancelled();
            const auto dictionary=device_input ? *hint : cugeo_geometry_cuda_group_dictionary::sample(z.ids,z.id_valid,z.rows);
            if (cugeo_geometry_cuda_group_dictionary::well_formed(dictionary)) {
                auto* unknown=reinterpret_cast<int*>(group_count);
                clear(unknown,sizeof(*unknown));
                cancelled();
                if (device_input) {
                    cugeo_geometry_cuda_group_dictionary::encode_verified<<<blocks(z.rows),128,0,run_stream()>>>(
                        d.ids,d.id_valid,z.rows,dictionary,session->codes,session->group_keys,session->group_valid,
                        reinterpret_cast<unsigned*>(unknown));
                } else {
                    cugeo_geometry_cuda_group_dictionary::encode<<<blocks(z.rows),128,0,run_stream()>>>(
                        d.ids,d.id_valid,z.rows,dictionary,session->codes,session->group_keys,session->group_valid,unknown);
                }
                launched(*stats);
                unsigned observed=0; download(&observed,reinterpret_cast<unsigned*>(unknown),1,*stats,true);
                const auto expected=device_input ? (1u<<dictionary.count)-1 : 0;
                if (observed==expected) { dictionary_selected=true; session->groups=dictionary.count; }
            }
        }
        if (z.rows>1 && !increasing_selected && !dictionary_selected) {
            cancelled(); id_keys<<<blocks(z.rows),128,0,run_stream()>>>(d,keys_a,rows_a); launched(*stats);
            const auto first=radix(pc,z.rows,keys_a,keys_b,rows_a,rows_b,workspace);
            auto* sorted=first ? rows_b : rows_a; auto* alternate=first ? rows_a : rows_b;
            cancelled(); validity_keys<<<blocks(z.rows),128,0,run_stream()>>>(d,sorted,keys_a); launched(*stats);
            if (radix(pc,z.rows,keys_a,keys_b,sorted,alternate,workspace,1)) sorted=alternate;
            // The inverse-map scatter must never overwrite its row-order input.
            if (sorted!=rows_b) device_copy(rows_b,sorted,mul(z.rows,8));
            cancelled(); run_heads<<<blocks(z.rows),128,0,run_stream()>>>(d,rows_b,keys_b); launched(*stats);
            auto reduce=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_REDUCE_CHECKED_U64,z.rows);
            reduce.input={keys_b,mul(z.rows,8)}; reduce.output={group_count,sizeof(cugeo_geometry_cuda_checked_sum)};
            primitive_execute(pc,reduce,workspace);
            auto scan=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64,z.rows);
            scan.input={keys_b,mul(z.rows,8)}; scan.output=scan.input;
            primitive_execute(pc,scan,workspace);
            cancelled(); scatter_groups<<<blocks(z.rows),128,0,run_stream()>>>(d,rows_b,keys_b,session->codes,session->group_keys,session->group_valid); launched(*stats);
            cugeo_geometry_cuda_checked_sum logical{}; download(&logical,group_count,1,*stats,true);
            if (logical.overflow || logical.value>z.rows) throw Failure(2,"group count overflow");
            session->groups=logical.value;
        }
        check(cudaStreamSynchronize(run_stream())); stats->grouping_ms=elapsed(begin);
        begin=Clock::now();
        if (covered && z.vertices)
            build_point_region_coverage(session.get(),density,coverage_grids,coverage_cells,
                                        coverage_words(density),coverage_scratch,workspace,*stats);
        check(cudaStreamSynchronize(run_stream())); stats->index_ms+=elapsed(begin);
        // Joined scratch remains resident and charged in session->arena;
        // only disjoint scratch can be freed before sizing directory work.
        if (!joined) scratch_owner=sx::DeviceArena{};
        begin=Clock::now();
        prepare_point_region_y_directory(session.get(),*stats,pc,max_part_edges);
        stats->retained_bytes=add(session->arena.physical_bytes(),
                                  session->point_region_y_arena.physical_bytes());
        check(cudaStreamSynchronize(run_stream())); stats->index_ms+=elapsed(begin);
        cancelled();
        observe(*stats);
        *output=session.release();
    });
}
extern "C" int cugeo_geometry_cuda_rt_execute_counts(cugeo_geometry_cuda_rt_query_session* session,const cugeo_geometry_cuda_rt_points* points,const cugeo_geometry_cuda_rt_identity* version,const cugeo_geometry_cuda_rt_options* options,
                                   int64_t* ids,uint8_t* id_valid,int64_t* output,uint64_t output_capacity,cugeo_geometry_cuda_rt_query_stats* stats) {
    return guarded(stats,[&] {
        if (!session || !points || !version || !options || !options->point_tile || !options->work_per_launch) throw Failure(1,"invalid descriptor");
        if (version->hi!=session->z.identity.hi || version->lo!=session->z.identity.lo || version->srid!=session->z.identity.srid || version->srid_mode!=session->z.identity.srid_mode) throw Failure(6,"stale zone index");
        assured(points->identity);
        mul(points->rows,32); // Prove all host coordinate span/pointer arithmetic.
        if (points->identity.srid!=session->z.identity.srid) throw Failure(1,"CRS mismatch");
        const auto* windows=run ? run->point_windows : nullptr;
        if (points->rows && (!points->states || (!windows && (!points->coordinates || !points->dimensions)))) throw Failure(1,"missing point buffers");
        const auto n=session->n,slots=session->groups;
        const auto max_output=run && run->dense_group_output ? slots : add(session->z.rows,1);
        if (output_capacity<max_output || (max_output && (!ids || !id_valid || !output)))
            throw Failure(2,"result capacity does not cover the admitted group output domain");
        const auto session_bytes=add(session->arena.physical_bytes(),
                                     session->point_region_y_arena.physical_bytes());
        entry(options->memory_cap,session_bytes);
        const auto pc=primitive_context();
        const auto temporary=primitive_bytes(pc,CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,slots);
        Admission admission(device_mutex());
        const auto room=usable(options->memory_cap,*stats,session_bytes);
        CUcontext current; check(cuCtxGetCurrent(&current));
        if (current!=session->context) throw Failure(3,"prepared query belongs to a different CUDA context");
        stats->retained_bytes=add(session->arena.physical_bytes(),
                                  session->point_region_y_arena.physical_bytes());
        stats->reused_index=1; stats->output_capacity=output_capacity;
        const auto fixed=layout_bytes({mul(slots,8),mul(slots,8),slots,mul(slots,8),mul(slots,8),8,24,4,4,temporary});
        const auto per_point=(windows ? 0 : 34)+sizeof(PointState);
        auto tile=std::min<uint64_t>({points->rows,options->point_tile,room>add(fixed,1024) ? (room-fixed-1024)/per_point : 0});
        if (points->rows && !tile) throw Failure(2,"group state and minimum point tile exceed memory budget");
        sx::DeviceArena arena; Drain drain;
        cugeo_geometry_cuda_rt_points first_batch{};
        for (;;) {
            try {
                if (windows && tile) {
                    const auto status=windows->load(windows->owner,0,tile,&first_batch);
                    if (status) throw Failure(status,"Point window loading failed");
                }
                const auto bytes=add(fixed,layout_bytes({mul(tile,windows ? 0 : 32),
                    windows ? 0 : tile,windows ? 0 : tile,mul(tile,sizeof(PointState))}));
                auto remaining=room;
                if (windows) {
                    const auto status=windows->room(windows->owner,&remaining);
                    if (status) throw Failure(status,"Point window sizing failed");
                }
                reserve(arena,bytes,std::min(room,remaining));
                break;
            } catch (const Failure& failure) {
                if (!windows || failure.code!=2 || tile<=1) throw;
                arena=sx::DeviceArena{};
                const auto status=windows->load(windows->owner,0,0,&first_batch);
                if (status) throw Failure(status,"Point window release failed");
                tile=std::max<uint64_t>(1,tile/2);
            }
        }
        admission.unlock();
        stats->scratch_bytes=arena.physical_bytes(); stats->planned_peak=add(stats->runtime_baseline,arena.physical_bytes()); stats->effective_point_tile=tile;
        auto* counts=arena.allocate<unsigned long long>(slots); auto* dids=arena.allocate<int64_t>(slots); auto* valid=arena.allocate<uint8_t>(slots); auto* dout=arena.allocate<int64_t>(slots);
        auto* selected=arena.allocate<uint64_t>(slots);
        auto* size=arena.allocate<unsigned long long>(1); auto* metrics=arena.allocate<unsigned long long>(3); auto* error=arena.allocate<int>(1); auto* pending=arena.allocate<int>(1);
        const cugeo_geometry_cuda_primitive_span workspace{arena.allocate<uint8_t>(temporary),temporary};
        auto* pcoords=arena.allocate<double>(windows ? 0 : tile*4); auto* pstate=arena.allocate<uint8_t>(windows ? 0 : tile); auto* pdim=arena.allocate<uint8_t>(windows ? 0 : tile); auto* states=arena.allocate<PointState>(tile);
        if (slots) clear(counts,slots*8); clear(size,8); clear(metrics,24); clear(error,4);
        // Fresh counters span every tile and continuation of the ORIGINAL domain.
        // Each logical point/region pair can contribute at most once.
        const bool bounded_counts=cugeo_geometry_cuda_cpp_signed_pair_count_fits(points->rows,session->z.rows);
        for (uint64_t base=0;base<points->rows;) {
            auto batch=*points; batch.rows=std::min(tile,points->rows-base);
            if (windows) {
                if (!base) batch=first_batch;
                else {
                    const auto status=windows->load(windows->owner,base,batch.rows,&batch);
                    if (status) throw Failure(status,"Point window loading failed");
                }
            } else {
                batch.coordinates=pcoords; batch.states=pstate; batch.dimensions=pdim;
                upload(pcoords,points->coordinates+4*base,batch.rows*4,*stats); upload(pstate,points->states+base,batch.rows,*stats); upload(pdim,points->dimensions+base,batch.rows,*stats);
            }
            auto begin=Clock::now();
            cancelled(); validate_points<<<blocks(batch.rows),128,0,run_stream()>>>(batch,error); launched(*stats);
            int failed; download(&failed,error,1,*stats,true); stats->validation_ms+=elapsed(begin);
            if (failed) throw Failure(1,"invalid point state or dimension");
            begin=Clock::now();
            cancelled(); start_points<<<blocks(batch.rows),128,0,run_stream()>>>(batch,states); launched(*stats);
            int more=1; bool continuation=false;
            while (more) {
                clear(pending,4);
                cancelled();
                const auto match=session->point_region_y.entries
                    ? (session->z.source_families ? match_step<true,true> : match_step<true,false>)
                    : (session->z.source_families ? match_step<false,true> : match_step<false,false>);
                match<<<blocks(batch.rows),128,0,run_stream()>>>(batch,session->z,session->tree,session->bounds,session->order,n,session->codes,session->edges,session->point_region_y,states,options->work_per_launch,counts,metrics,pending,error,bounded_counts);
                launched(*stats);
                stats->continuation_launches+=continuation; continuation=true;
                download(&more,pending,1,*stats,true);
            }
            stats->matching_ms+=elapsed(begin); base+=batch.rows;
        }
        int failed; download(&failed,error,1,*stats,true);
        if (failed) throw Failure(2,"signed count overflow");
        auto begin=Clock::now();
        auto select=primitive_request(CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64,slots);
        select.input={counts,mul(slots,8)}; select.output={selected,mul(slots,8)}; select.values_output={size,8};
        primitive_execute(pc,select,workspace);
        if (slots) { cancelled(); assemble<<<blocks(slots),128,0,run_stream()>>>(session->group_keys,session->group_valid,selected,counts,dids,valid,dout,size); launched(*stats); }
        unsigned long long count; download(&count,size,1,*stats,true); stats->output_count=count; stats->grouping_ms=elapsed(begin);
        if (run && run->device_count) {
            check(cudaMemcpyAsync(run->device_count,size,8,cudaMemcpyDeviceToDevice,run_stream())); run->d2d_bytes=add(run->d2d_bytes,8);
        }
        if (count>max_output) throw Failure(3,"internal result count overflow");
        begin=Clock::now(); download(ids,dids,count,*stats); download(id_valid,valid,count,*stats); download(output,dout,count,*stats);
        unsigned long long m[3]; download(m,metrics,3,*stats,true); stats->candidate_pairs=m[0]; stats->matched_pairs=m[1]; stats->sensitive_edges=m[2];
        stats->export_ms=elapsed(begin); observe(*stats);
    });
}
extern "C" void cugeo_geometry_cuda_rt_release_zones(cugeo_geometry_cuda_rt_query_session* session) { Admission lock(device_mutex()); cudaSetDevice(runtime_device()); delete session; }
extern "C" int cugeo_geometry_cuda_rt_intersects_pairs(const cugeo_geometry_cuda_rt_points* points,const cugeo_geometry_cuda_rt_zones* zones,const uint64_t* targets,
    const cugeo_geometry_cuda_rt_options* options,uint8_t* output,uint8_t* validity,uint64_t capacity,cugeo_geometry_cuda_rt_query_stats* stats) {
    return guarded(stats,[&] {
        if (!points || !zones || !options || !options->point_tile || !options->work_per_launch) throw Failure(1,"invalid paired descriptor");
        assured(points->identity); assured(zones->identity);
        if (points->identity.srid!=zones->identity.srid) throw Failure(1,"CRS mismatch");
        const auto& z=*zones;
        if (!z.row_parts || !z.part_rings || !z.ring_coordinates || (z.vertices && !z.coordinates)
            || (z.rows && (!z.states || !z.dimensions || !z.families))) throw Failure(1,"missing zone buffer");
        if (points->rows && (!points->coordinates || !points->states || !points->dimensions || !targets)) throw Failure(1,"missing paired point/target buffer");
        if (capacity<points->rows || (points->rows && (!output || !validity))) throw Failure(2,"paired output capacity below row count");
        mul(points->rows,32); mul(points->rows,8);
        if (z.vertices>INT64_MAX || z.rows>INT64_MAX) throw Failure(2,"size domain overflow");
        const auto bounds_scratch=region_bounds_bytes(region_view(z),false);
        const auto fixed=layout_bytes({mul(z.vertices,32),mul(add(z.rows,1),8),mul(add(z.parts,1),8),mul(add(z.rings,1),8),
            z.rows,z.rows,z.rows,z.source_families ? z.rows : 0,mul(z.rows,sizeof(Box)),bounds_scratch,4,4,24});
        Admission admission(device_mutex());
        const auto room=usable(options->memory_cap,*stats);
        const auto per_pair=32+2+8+sizeof(PointState)+2;
        const auto tile=std::min<uint64_t>({points->rows,options->point_tile,room>add(fixed,2048) ? (room-fixed-2048)/per_pair : 0});
        if (points->rows && !tile) throw Failure(2,"zone input and minimum paired tile exceed capacity");
        const auto bytes=layout_bytes({fixed,mul(tile,32),tile,tile,mul(tile,8),mul(tile,sizeof(PointState)),tile,tile});
        sx::DeviceArena arena; Drain drain; reserve(arena,bytes,room); admission.unlock();
        stats->scratch_bytes=arena.physical_bytes(); stats->planned_peak=add(stats->runtime_baseline,arena.physical_bytes());
        stats->effective_point_tile=tile; stats->output_capacity=capacity;
        ZonesView d(z);
        #define COPY_PAIR(field,type,count) {auto* value=arena.allocate<type>(count); upload(value,z.field,count,*stats); d.field=value;}
        COPY_PAIR(coordinates,double,z.vertices*4); COPY_PAIR(row_parts,uint64_t,z.rows+1);
        COPY_PAIR(part_rings,uint64_t,z.parts+1); COPY_PAIR(ring_coordinates,uint64_t,z.rings+1);
        COPY_PAIR(states,uint8_t,z.rows); COPY_PAIR(families,uint8_t,z.rows); COPY_PAIR(dimensions,uint8_t,z.rows);
        if (z.source_families) COPY_PAIR(source_families,uint8_t,z.rows);
        #undef COPY_PAIR
        d.ids=nullptr; d.id_valid=nullptr;
        auto* bounds=arena.allocate<Box>(z.rows);
        const cugeo_geometry_cuda_primitive_span bounds_workspace{arena.allocate<uint8_t>(bounds_scratch),bounds_scratch};
        auto* error=arena.allocate<int>(1); auto* pending=arena.allocate<int>(1); auto* metrics=arena.allocate<unsigned long long>(3);
        auto* pcoords=arena.allocate<double>(tile*4); auto* pstate=arena.allocate<uint8_t>(tile); auto* pdim=arena.allocate<uint8_t>(tile);
        auto* selected=arena.allocate<uint64_t>(tile); auto* states=arena.allocate<PointState>(tile);
        auto* values=arena.allocate<uint8_t>(tile); auto* valid=arena.allocate<uint8_t>(tile);
        clear(error,4); clear(metrics,24);
        auto begin=Clock::now();
        cancelled(); validate_offsets<<<blocks(std::max({z.rows,z.parts,z.rings})+1),128,0,run_stream()>>>(d,error); launched(*stats);
        cancelled(); validate_geometry<<<blocks(std::max<uint64_t>({z.rows,z.rings,z.vertices,1})),128,0,run_stream()>>>(d,error,false); launched(*stats);
        int failed; download(&failed,error,1,*stats,true); stats->validation_ms=elapsed(begin);
        if (failed&1) throw Failure(1,"invalid zone offsets or ring encoding");
        if (failed) throw Failure(5,"region rows with a non-finite X or Y are not supported");
        begin=Clock::now();
        region_bounds(d,bounds,nullptr,bounds_workspace,*stats);
        check(cudaStreamSynchronize(run_stream()));
        int more=0; bool continuation=false;
        stats->index_ms=elapsed(begin); // Bounds only; no BVH or grouping for pairing.
        for (uint64_t base=0;base<points->rows;) {
            auto p=*points; p.rows=std::min(tile,points->rows-base);
            if (p.operand_rows.keys) {
                p.operand_rows.first+=base;
            } else {
                p.coordinates=pcoords; p.states=pstate; p.dimensions=pdim;
                upload(pcoords,points->coordinates+4*base,p.rows*4,*stats);
                upload(pstate,points->states+base,p.rows,*stats);
                upload(pdim,points->dimensions+base,p.rows,*stats);
            }
            upload(selected,targets+base,p.rows,*stats);
            begin=Clock::now();
            cancelled(); validate_points<<<blocks(p.rows),128,0,run_stream()>>>(p,error); launched(*stats);
            cancelled(); start_pairs<<<blocks(p.rows),128,0,run_stream()>>>(p,d,selected,states,values,valid,error); launched(*stats);
            download(&failed,error,1,*stats,true); stats->validation_ms+=elapsed(begin);
            if (failed) throw Failure(1,"invalid point state, dimension or paired target row");
            begin=Clock::now(); more=1; continuation=false;
            while (more) {
                clear(pending,4);
                cancelled();
                (d.source_families ? pairs_step<true> : pairs_step<false>)<<<blocks(p.rows),128,0,run_stream()>>>(p,d,bounds,states,options->work_per_launch,values,metrics,pending);
                launched(*stats);
                stats->continuation_launches+=continuation; continuation=true; download(&more,pending,1,*stats,true);
            }
            stats->matching_ms+=elapsed(begin); begin=Clock::now();
            download(output+base,values,p.rows,*stats); download(validity+base,valid,p.rows,*stats);
            stats->export_ms+=elapsed(begin); base+=p.rows;
        }
        unsigned long long m[3]; download(m,metrics,3,*stats,true);
        stats->candidate_pairs=m[0]; stats->matched_pairs=m[1]; stats->sensitive_edges=m[2]; stats->output_count=points->rows;
        observe(*stats);
    });
}

namespace {
CUcontext primary_context() {
    check(cudaSetDevice(runtime_device()));
    CUcontext primary,current; check(cuDevicePrimaryCtxRetain(&primary,runtime_device()));
    auto status=cuCtxGetCurrent(&current); cuDevicePrimaryCtxRelease(runtime_device()); check(status);
    if (current!=primary) throw Failure(3,"runtime requires the selected device primary CUDA context");
    return current;
}
cudaStream_t stream_checked(void* stream) {
    const auto context=primary_context();
    if (!stream) throw Failure(1,"explicit non-default stream required");
    CUcontext owner; check(cuStreamGetCtx(reinterpret_cast<CUstream>(stream),&owner));
    if (owner!=context) throw Failure(3,"stream context mismatch");
    return reinterpret_cast<cudaStream_t>(stream);
}
// An empty span's pointer may sit at the end of its allocation, so only
// spans with elements are checked.
void device_pointer(const void* p,uint64_t elements) {
    if (!p || !elements) return;
    cudaPointerAttributes a{}; check(cudaPointerGetAttributes(&a,p));
    if (a.type!=cudaMemoryTypeDevice || a.device!=runtime_device()) throw Failure(1,"expected selected-device buffer");
}
template<class Zones> void zone_pointers(const Zones& z) {
    device_pointer(z.coordinates,z.vertices); device_pointer(z.row_parts,z.rows+1); device_pointer(z.part_rings,z.parts+1);
    device_pointer(z.ring_coordinates,z.rings+1); device_pointer(z.states,z.rows); device_pointer(z.families,z.rows);
    device_pointer(z.dimensions,z.rows); device_pointer(z.ids,z.rows); device_pointer(z.id_valid,z.rows);
    device_pointer(z.source_families,z.rows);
    if (z.identity.srid_mode==1) device_pointer(z.row_srid,z.rows);
}
template<class F> int runtime_guard(F f) {
    last_error.clear();
    try { primary_context(); f(); return 0; }
    catch (const Failure& e) { last_error=e.what(); return e.code; }
    catch (const std::bad_alloc& e) { last_error=e.what(); return 10; }
    catch (const std::exception& e) { last_error=e.what(); return 3; }
}
__global__ void runtime_delay(uint64_t ticks) {
    const auto start=clock64(); while (clock64()-start<ticks) __nanosleep(1000);
}
}
struct cugeo_geometry_cuda_rt_runtime_buffer { sx::DeviceArena arena; };
extern "C" int cugeo_geometry_cuda_rt_runtime_identity(uint64_t* context,uint64_t* granularity) {
    return runtime_guard([&] {
        if (!context || !granularity) throw Failure(1,"missing identity output");
        cudaFuncAttributes a{}; check(cudaFuncGetAttributes(&a,runtime_delay));
        if (a.localSizeBytes) throw Failure(3,"unbudgeted runtime kernel local memory");
        local_check(); *context=reinterpret_cast<uint64_t>(primary_context()); *granularity=sx::DeviceArena::granularity(runtime_device());
    });
}
extern "C" int cugeo_geometry_cuda_rt_runtime_allocate(uint64_t bytes,uint64_t cap,cugeo_geometry_cuda_rt_runtime_buffer** buffer,void** address,cugeo_geometry_cuda_rt_query_stats* stats) {
    // The presampled binding covers this call only: a host allocator callback
    // that re-enters cugeo_geometry_cuda_rt_runtime_allocate on this thread samples as usual.
    const bool sampled=std::exchange(caller_sampled,false);
    struct Restore { bool sampled; ~Restore() { caller_sampled=sampled; } } restore{sampled};
    return runtime_guard([&] {
        if (!buffer || !address || !stats || !bytes) throw Failure(1,"invalid allocation descriptor");
        Admission lock(device_mutex()); *buffer=nullptr; *address=nullptr; *stats={};
        // A presampled caller has admitted the allocation, so its reservation
        // samples no device-wide telemetry (runtime_baseline and observed_peak
        // stay 0); an ordinary caller samples at entry and after reservation.
        // A reservation launches no kernels; identity and compute entries
        // validate kernel readiness independently of memory admission.
        check(cudaSetDevice(runtime_device()));
        auto room=sampled ? cap : allocation_room(cap,*stats);
        if (sampled) room-=room%runtime_granularity();
        auto result=std::make_unique<cugeo_geometry_cuda_rt_runtime_buffer>(); reserve(result->arena,bytes,room);
        *address=result->arena.allocate<uint8_t>(bytes); stats->retained_bytes=result->arena.physical_bytes();
        stats->planned_peak=add(stats->runtime_baseline,stats->retained_bytes);
        if (!sampled) observe(*stats);
        *buffer=result.release();
    });
}
extern "C" void cugeo_geometry_cuda_rt_runtime_free(cugeo_geometry_cuda_rt_runtime_buffer* buffer) {
    // The owner must have completed all stream consumers before this call.
    Admission lock(device_mutex()); cudaSetDevice(runtime_device()); delete buffer;
}
extern "C" cugeo_geometry_cuda_rt_cancel_token* cugeo_geometry_cuda_rt_cancel_create() { return new(std::nothrow) cugeo_geometry_cuda_rt_cancel_token(); }
extern "C" void cugeo_geometry_cuda_rt_cancel_request(cugeo_geometry_cuda_rt_cancel_token* token) { if (token) token->requested.store(true); }
extern "C" void cugeo_geometry_cuda_rt_cancel_release(cugeo_geometry_cuda_rt_cancel_token* token) { delete token; }
extern "C" uint64_t cugeo_geometry_cuda_rt_cancel_progress(cugeo_geometry_cuda_rt_cancel_token* token) { return token ? token->submissions.load() : 0; }
int cugeo_geometry_cuda::preparation::prepare_device(const cugeo_geometry_cuda_rt_zones* input,const cugeo_geometry_cuda_rt_options* options,void* stream,cugeo_geometry_cuda_rt_cancel_token* cancel,
    cugeo_geometry_cuda_rt_query_session** result,cugeo_geometry_cuda_rt_query_stats* stats,uint64_t* d2d_bytes,const cugeo_geometry_cuda_group_dictionary::Dictionary* dictionary,bool increasing_keys) {
    int outcome=0;
    auto status=runtime_guard([&] {
        if (!input || !d2d_bytes) throw Failure(1,"missing runtime query descriptor");
        RunContext context; context.stream=stream_checked(stream); context.cancel=cancel; context.device_input=true; RunScope scope(context);
        context.group_dictionary=dictionary;
        context.increasing_group_keys=increasing_keys;
        zone_pointers(*input);
        outcome=cugeo_geometry_cuda_rt_prepare_zones(input,options,result,stats); *d2d_bytes=context.d2d_bytes;
    });
    return status ? status : outcome;
}
int cugeo_geometry_cuda::preparation::prepare_selected_device(const ZonesView* input,const uint64_t* source_rows,
    const cugeo_geometry_cuda_rt_options* options,void* stream,cugeo_geometry_cuda_rt_cancel_token* cancel,cugeo_geometry_cuda_rt_query_session** result,
    cugeo_geometry_cuda_rt_query_stats* stats,uint64_t* d2d_bytes,const cugeo_geometry_cuda_group_dictionary::Dictionary* dictionary) {
    int outcome=0;
    auto status=runtime_guard([&] {
        if (!input || !d2d_bytes || (input->rows && !source_rows) || input->coordinate_stride!=4)
            throw Failure(1,"missing selected-region runtime descriptor");
        RunContext context; context.stream=stream_checked(stream); context.cancel=cancel; context.device_input=true;
        context.group_dictionary=dictionary; context.region_source_rows=source_rows;
        RunScope scope(context);
        zone_pointers(*input); device_pointer(source_rows,input->rows);
        const cugeo_geometry_cuda_rt_zones zones=input->zones();
        outcome=cugeo_geometry_cuda_rt_prepare_zones(&zones,options,result,stats); *d2d_bytes=context.d2d_bytes;
    });
    return status ? status : outcome;
}
extern "C" int cugeo_geometry_cuda_rt_prepare_zones_stream(const cugeo_geometry_cuda_rt_zones* input,const cugeo_geometry_cuda_rt_options* options,void* stream,cugeo_geometry_cuda_rt_cancel_token* cancel,
    cugeo_geometry_cuda_rt_query_session** result,cugeo_geometry_cuda_rt_query_stats* stats,uint64_t* d2d_bytes) {
    return cugeo_geometry_cuda::preparation::prepare_device(input,options,stream,cancel,result,stats,d2d_bytes,nullptr);
}
namespace {
int execute_counts_stream(cugeo_geometry_cuda_rt_query_session* session,const cugeo_geometry_cuda_rt_points* input,const cugeo_geometry_cuda_rt_identity* version,const cugeo_geometry_cuda_rt_options* options,
    void* stream,cugeo_geometry_cuda_rt_cancel_token* cancel,int64_t* ids,uint8_t* valid,int64_t* counts,uint64_t* device_count,uint64_t capacity,cugeo_geometry_cuda_rt_query_stats* stats,uint64_t* d2d_bytes,bool dense,const cugeo_geometry_cuda_cpp_point_windows* windows=nullptr) {
    int outcome=0;
    auto status=runtime_guard([&] {
        if (!input || !device_count || !d2d_bytes) throw Failure(1,"missing runtime query descriptor");
        RunContext context; context.stream=stream_checked(stream); context.cancel=cancel; context.device_input=true;
        context.device_output=true; context.device_count=device_count; context.dense_group_output=dense; context.point_windows=windows; RunScope scope(context);
        if (!windows) { device_pointer(input->coordinates,input->rows); device_pointer(input->dimensions,input->rows); }
        device_pointer(input->states,input->rows); device_pointer(ids,capacity); device_pointer(valid,capacity);
        device_pointer(counts,capacity); device_pointer(device_count,1);
        outcome=cugeo_geometry_cuda_rt_execute_counts(session,input,version,options,ids,valid,counts,capacity,stats); *d2d_bytes=context.d2d_bytes;
    });
    return status ? status : outcome;
}
}
extern "C" int cugeo_geometry_cuda_rt_execute_counts_stream(cugeo_geometry_cuda_rt_query_session* session,const cugeo_geometry_cuda_rt_points* input,const cugeo_geometry_cuda_rt_identity* version,const cugeo_geometry_cuda_rt_options* options,
    void* stream,cugeo_geometry_cuda_rt_cancel_token* cancel,int64_t* ids,uint8_t* valid,int64_t* counts,uint64_t* device_count,uint64_t capacity,cugeo_geometry_cuda_rt_query_stats* stats,uint64_t* d2d_bytes) {
    return execute_counts_stream(session,input,version,options,stream,cancel,ids,valid,counts,device_count,capacity,stats,d2d_bytes,false);
}
extern "C" int cugeo_geometry_cuda_cpp_execute_counts_dense_stream(cugeo_geometry_cuda_rt_query_session* session,const cugeo_geometry_cuda_rt_points* input,const cugeo_geometry_cuda_rt_identity* version,const cugeo_geometry_cuda_rt_options* options,
    void* stream,cugeo_geometry_cuda_rt_cancel_token* cancel,int64_t* ids,uint8_t* valid,int64_t* counts,uint64_t* device_count,uint64_t capacity,cugeo_geometry_cuda_rt_query_stats* stats,uint64_t* d2d_bytes,const cugeo_geometry_cuda_cpp_point_windows* windows) {
    return execute_counts_stream(session,input,version,options,stream,cancel,ids,valid,counts,device_count,capacity,stats,d2d_bytes,true,windows);
}
extern "C" int cugeo_geometry_cuda_rt_runtime_stream_create(void** stream) {
    return runtime_guard([&] { if (!stream) throw Failure(1,"missing stream output"); check(cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t*>(stream),cudaStreamNonBlocking)); });
}
extern "C" int cugeo_geometry_cuda_rt_runtime_stream_sync(void* stream) { return runtime_guard([&] { check(cudaStreamSynchronize(stream_checked(stream))); }); }
extern "C" int cugeo_geometry_cuda_rt_runtime_stream_free(void* stream) { return runtime_guard([&] { check(cudaStreamDestroy(stream_checked(stream))); }); }
extern "C" int cugeo_geometry_cuda_rt_runtime_copy(void* destination,const void* source,uint64_t bytes,int kind,void* stream) {
    return runtime_guard([&] {
        if (kind<1 || kind>3 || (bytes && (!destination || !source))) throw Failure(1,"invalid transfer descriptor");
        const auto s=stream_checked(stream);
        if (kind!=2) device_pointer(destination,bytes); if (kind!=1) device_pointer(source,bytes);
        if (bytes) check(cudaMemcpyAsync(destination,source,bytes,static_cast<cudaMemcpyKind>(kind),s));
    });
}
extern "C" int cugeo_geometry_cuda_rt_runtime_host_allocate(uint64_t bytes,void** address) {
    return runtime_guard([&] {
        if (!address || !bytes) throw Failure(1,"invalid host allocation");
        const auto status=cudaHostAlloc(address,bytes,cudaHostAllocDefault);
        // cudaHostAlloc reports exhausted page-locked host memory as cudaErrorMemoryAllocation.
        if (status==cudaErrorMemoryAllocation) throw Failure(10,cudaGetErrorString(status));
        check(status);
    });
}
extern "C" int cugeo_geometry_cuda_rt_runtime_host_free(void* address) { return runtime_guard([&] { check(cudaFreeHost(address)); }); }
namespace {
int teardown_status(cudaError_t e) noexcept { return e==cudaSuccess ? 0 : e==cudaErrorMemoryAllocation ? 2 : 3; }
}
extern "C" int cugeo_geometry_cuda_rt_teardown_stream_sync(void* stream) {
    return stream ? teardown_status(cudaStreamSynchronize(static_cast<cudaStream_t>(stream))) : 1;
}
extern "C" int cugeo_geometry_cuda_rt_teardown_host_free(void* address) { return teardown_status(cudaFreeHost(address)); }
extern "C" int cugeo_geometry_cuda_rt_runtime_test_delay(void* stream,uint64_t milliseconds) {
    return runtime_guard([&] {
        if (milliseconds>1000) throw Failure(1,"test delay is limited to one second");
        int rate; check(cudaDeviceGetAttribute(&rate,cudaDevAttrClockRate,runtime_device()));
        runtime_delay<<<1,1,0,stream_checked(stream)>>>(mul(milliseconds,uint64_t(rate))); check(cudaGetLastError());
    });
}

extern "C" int cugeo_geometry_cuda_cpp_intersects_pairs_stream(const cugeo_geometry_cuda_rt_points* points,const cugeo_geometry_cuda_rt_zones* zones,
    const uint64_t* targets,const cugeo_geometry_cuda_rt_options* options,void* stream,cugeo_geometry_cuda_rt_cancel_token* cancel,uint8_t* values,uint8_t* validity,
    uint64_t capacity,cugeo_geometry_cuda_rt_query_stats* stats,uint64_t* d2d_bytes) {
    int outcome=0;
    const auto status=runtime_guard([&] {
        if (!points || !zones || !d2d_bytes) throw Failure(1,"missing SDK paired descriptor");
        RunContext context; context.stream=stream_checked(stream); context.cancel=cancel; context.device_input=true;
        context.device_output=true; RunScope scope(context);
        device_pointer(points->coordinates,points->rows); device_pointer(points->states,points->rows);
        device_pointer(points->dimensions,points->rows); zone_pointers(*zones);
        device_pointer(targets,points->rows); device_pointer(values,capacity); device_pointer(validity,capacity);
        outcome=cugeo_geometry_cuda_rt_intersects_pairs(points,zones,targets,options,values,validity,capacity,stats);
        *d2d_bytes=context.d2d_bytes;
    });
    return status ? status : outcome;
}
