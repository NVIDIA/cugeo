// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "fragment_internal.hpp"
#include "point_region_continuation.hpp"
#include "point_region_order.hpp"
#include "point_windows.hpp"
#include "../device/point_region_classification.h"
#include "../preparation/point_region_y_key.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

using Control = cugeo_geometry_cuda_point_region_classification_control;
using Summary = cugeo_geometry_cuda_point_region_classification_summary;



struct Lanes {
    std::unique_ptr<Buffer> storage;
    uint64_t rows = 0;
};

Lanes allocate_lanes(Context* c, uint64_t rows) {
    Lanes lanes;
    lanes.storage = std::make_unique<Buffer>(
        c, cugeo_geometry_cuda_cpp_point_region_classification_state_bytes(rows));
    lanes.rows = rows;
    return lanes;
}

// Appended extras: double-buffered (Point entry, local region) words plus
// the entry sort's scratch; for extras pages also the page's group layout
// (a page holds at most one multi Point per extra).
struct Extras {
    std::unique_ptr<Buffer> storage;
    uint64_t* entries = nullptr;
    uint32_t* regions = nullptr;
    uint8_t* scratch = nullptr;
    uint32_t *order = nullptr, *starts = nullptr;
    uint64_t* groups = nullptr;
    uint64_t capacity = 0, scratch_bytes = 0;
};

Extras allocate_extras(Context* c, uint64_t capacity, bool paged = false) {
    Extras extras;
    extras.capacity = std::max<uint64_t>(capacity, 1);
    submitted(cugeo_geometry_cuda_cpp_point_region_classification_assemble_scratch(
        extras.capacity, &extras.scratch_bytes));
    Layout layout;
    const auto entries = layout.slot(mul(extras.capacity, 2 * sizeof(uint64_t)));
    const auto regions = layout.slot(mul(extras.capacity, 2 * sizeof(uint32_t)));
    const auto scratch = layout.slot(extras.scratch_bytes);
    const auto order =
        paged ? layout.slot(mul(extras.capacity, sizeof(uint32_t))) : 0;
    const auto starts =
        paged ? layout.slot(mul(add(extras.capacity, 1), sizeof(uint32_t)))
              : 0;
    const auto groups = paged ? layout.slot(sizeof(uint64_t)) : 0;
    extras.storage = std::make_unique<Buffer>(c, layout.bytes);
    extras.entries = at<uint64_t>(*extras.storage, entries);
    extras.regions = at<uint32_t>(*extras.storage, regions);
    extras.scratch = at<uint8_t>(*extras.storage, scratch);
    if (paged) {
        extras.order = at<uint32_t>(*extras.storage, order);
        extras.starts = at<uint32_t>(*extras.storage, starts);
        extras.groups = at<uint64_t>(*extras.storage, groups);
    }
    return extras;
}

// The largest extras of at most `capacity` (halving) that fit, or none.
Extras fitting_extras(Context* c, uint64_t capacity, bool paged = false) {
    for (;;) {
        try {
            return allocate_extras(c, capacity, paged);
        } catch (const Failure& failure) {
            if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY || capacity <= 1) throw;
        }
        capacity /= 2;
    }
}

uint64_t logical_bytes(const std::unique_ptr<Buffer>& buffer) {
    return buffer ? buffer->logical_bytes : 0;
}

// `last`, when given, is the drain this read retires: nothing is queued
// after it.
Control read_classification(Context* c, Control* control, cugeo_geometry_cuda_stats* stats,
                            cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,
                            Drain* last = nullptr) {
    Control host{};
    download(c, &host, control, sizeof(host));
    if (last)
        last->retire();
    else
        synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
    ++stats->scalar_reads;
    ++telemetry->scalar_reads;
    ++telemetry->progress_scalar_reads;
    require(!host.traversal.error, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "point-region classification telemetry overflow");
    require(!host.fault, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "point-region classification invariant violated");
    return host;
}

}  // namespace

cugeo_geometry_cuda_status classify_prepared_point_regions(
    void* context, void* point_resource, void* index_resource,
    const cugeo_geometry_cuda_cuda_point_region_classification_desc* request, void* cancel,
    void** out, cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* points = static_cast<Geometry*>(point_resource);
        auto* index = static_cast<Index*>(index_resource);
        Scope scope(c);
        launched(cugeo_geometry_cuda_cpp_point_region_classification_ready(),
                 "point-region classification kernel readiness check failed");
        launched(cugeo_geometry_cuda_cpp_query_ready(), "point-region classification kernel readiness check failed");
        require(same_identity(request->expected_point_identity,
                              points->identity),
                CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
                "point-region classification Point identity is stale");

        const Prepared prepared(c, points, index, request->spatial);
        PointWindows windows(c,stats,points,prepared.domain.point_begin);
        windows.admit(prepared.domain.point_begin,prepared.domain.region_count ? prepared.domain.point_count : 0);
        auto point_view=windows.view;
        require(request->spatial.operand_order == CUGEO_GEOMETRY_CUDA_POINT_REGION &&
                    request->spatial.consumer == CUGEO_GEOMETRY_CUDA_COUNT_ROWS &&
                    ((request->spatial.operation >= CUGEO_GEOMETRY_CUDA_INTERSECTS &&
                      request->spatial.operation <= CUGEO_GEOMETRY_CUDA_COVERED_BY) ||
                     request->spatial.operation == CUGEO_GEOMETRY_CUDA_TOUCHES),
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "classification requires topology Point-to-Region CountRows "
                "spatial metadata");
        const auto& domain = prepared.domain;
        // Per-Point counts are 32-bit; one Point matches each region row at
        // most once, so the whole region domain bounds every count.
        require(domain.region_count <= UINT32_MAX, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "point-region classification region domain exceeds 32-bit "
                "match counts");
        require(domain.point_count <= uint64_t(INT64_MAX), CUGEO_GEOMETRY_CUDA_CAPACITY,
                "point-region classification Point domain exceeds CUB extent");

        telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        telemetry->first_point = domain.point_begin;
        telemetry->point_count = domain.point_count;
        telemetry->region_count = domain.region_count;
        if (domain.point_count && domain.region_count)
            point_region_path(prepared.view, false, &telemetry->branch,
                              &telemetry->fallback_reason);
        stats->point_region_path = {telemetry->branch,
                                    telemetry->fallback_reason};

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);

        auto result = std::make_unique<Result>(c);
        result->kind = CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS;
        result->capacity = result->length = domain.point_count;
        result->first_point = domain.point_begin;
        result->region_count = domain.region_count;
        {
            Layout layout;
            const auto counts =
                layout.slot(mul(domain.point_count, sizeof(uint32_t)));
            const auto first =
                layout.slot(mul(domain.point_count, sizeof(uint64_t)));
            result->buffer = std::make_unique<Buffer>(c, layout.bytes);
            result->match_counts = at<uint32_t>(*result->buffer, counts);
            result->first_regions = at<uint64_t>(*result->buffer, first);
        }

        uint64_t summary_scratch_bytes = 0;
        submitted(cugeo_geometry_cuda_cpp_point_region_classification_summary_scratch(
            domain.point_count, &summary_scratch_bytes));
        Layout scratch_layout;
        const auto control_offset = scratch_layout.slot(sizeof(Control));
        const auto summary_offset = scratch_layout.slot(sizeof(Summary));
        const auto selected_offset = scratch_layout.slot(sizeof(uint64_t));
        const auto page_offset = scratch_layout.slot(4 * sizeof(uint64_t));
        const auto reduce_offset = scratch_layout.slot(summary_scratch_bytes);
        Buffer scratch(c, scratch_layout.bytes);
        auto* control = at<Control>(scratch, control_offset);
        auto* summary_output = at<Summary>(scratch, summary_offset);
        auto* selected = at<uint64_t>(scratch, selected_offset);
        auto* page_words = at<uint64_t>(scratch, page_offset);
        auto* reduce_scratch = at<uint8_t>(scratch, reduce_offset);

        windows.prepare(domain.point_begin,domain.region_count ? domain.point_count : 0);
        uint64_t resident = 0;
        submitted(
            cugeo_geometry_cuda_cpp_point_region_classification_resident_lanes(&resident));
        const auto baseline =
            std::min(c->options.point_tile, domain.point_count);
        const auto wide = point_region_group_lane_rows(
            windows.size(domain.point_count), c->options.point_tile, resident,
            point_region_state_capacity_rows(
                c->cap(0), c->granularity,
                cugeo_geometry_cuda::fragments::kPointRegionGroupLaneBytes));
        Lanes lanes;
        if (wide > baseline) {
            try {
                lanes = allocate_lanes(c, wide);
            } catch (const Failure& failure) {
                if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
            }
        }
        if (!lanes.storage) lanes = allocate_lanes(c, baseline);
        // Points in flight: group lanes may exceed the Point domain (one
        // warp per possible group), but never hold more Points than it.
        telemetry->admitted_point_tile_rows =
            std::min(lanes.rows, windows.size(domain.point_count));
        telemetry->adaptive_state_logical_bytes = lanes.storage->logical_bytes;
        const bool evaluate = domain.point_count && domain.region_count;
        // One extra per Point is the first guess, raised to the largest ratio
        // an earlier classification against this index needed (plus 1/16):
        // consecutive chunks of one input match alike, so they need not each
        // rerun. A pass that needs more still reports the exact number and
        // is rerun once with that capacity.
        uint64_t guess = domain.point_count;
        if (evaluate && index->classification_extras_ratio) {
            const double wanted = double(domain.point_count) *
                                  double(index->classification_extras_ratio) /
                                  65536. * 17. / 16.;
            if (wanted > double(guess))
                guess = wanted < 9.0e18 ? uint64_t(wanted) + 1 : guess;
        }
        // Extras that do not fit at the guess are tried at halving
        // capacities: a pass reports the exact need either way.
        Extras extras;
        if (evaluate && guess > domain.point_count) {
            try {
                extras = allocate_extras(c, guess);
            } catch (const Failure& failure) {
                if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
            }
        }
        if (!extras.storage)
            extras = fitting_extras(c, evaluate ? domain.point_count : 0);
        PointOrder point_order;
        // `order_sort`: the sort pages every window's Point order reuses.
        // `order_page`: the page a pass walks when the order declined.
        SortStorage order_sort, order_page;
        const auto workspace_bytes = [&] {
            return add(add(add(add(add(scratch.logical_bytes,
                                       lanes.storage->logical_bytes),
                                   logical_bytes(extras.storage)),
                               point_order.logical_bytes()),
                           logical_bytes(order_page.storage)),
                       logical_bytes(order_sort.storage));
        };

        // Every async-referenced buffer above outlives this drain.
        Drain drain{c};
        submitted(cugeo_geometry_cuda_cpp_point_region_classification_initialize(
            result->match_counts, result->first_regions, domain.point_count,
            lanes.storage->address, lanes.rows, control, c->stream));
        stats->kernel_launches += 2;
        submitted(cugeo_geometry_cuda_cpp_query_reset(&control->traversal, c->stream));
        preflight(c, &point_view, prepared, request->spatial, &control->traversal,
                  cancel, stats);
        checkpoint(cancel);
        if (evaluate && !points->wkb) {
            point_order = build_point_order(c, &point_view, prepared,
                                            lanes.rows, order_sort, stats);
            if (point_order.declined) {
                // Not even the whole domain's layout fits: pass one walks
                // row pages, each ordered alone in one page's sort storage,
                // and the extras take the room the page leaves.
                extras = Extras{};
                order_page = point_order_page(c, domain.point_count);
                try {
                    extras = fitting_extras(c, guess);
                } catch (const Failure& failure) {
                    if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY ||
                        !order_page.storage)
                        throw;
                }
            }
            telemetry->point_order_pages =
                order_page.storage
                    ? (domain.point_count - 1) / order_page.rows + 1
                    : point_order.pages;
            telemetry->point_order_declines =
                point_order.declined && !order_page.storage;
        }
        telemetry->logical_workspace_peak_bytes = workspace_bytes();

        // Persistent warps carry live groups across launches, so a wider
        // quantum only trims launches and host progress reads while one
        // launch stays well inside the cancellation interval.
        const auto work =
            point_region_proximity_work_quantum(c->options.work_per_launch);
        // A pass over `groups` (null: the identity) of `rows` Points of
        // `pass_domain`, whose per-Point words start at `counts` and
        // `firsts`, until the control block counts `expected` completed
        // Points. `launches` is the launches per progress read, doubled after
        // each read up to kPointRegionMaxLaunchesPerCheckpoint. The first
        // read comes after no more launches than the rows take when every
        // warp completes a full group per launch.
        auto run_pass = [&](const cugeo_geometry_cuda_query_domain& pass_domain,
                            const cugeo_geometry_cuda::fragments::PointRegionGroups* groups,
                            uint32_t* counts, uint64_t* firsts, uint64_t rows,
                            uint64_t expected, uint64_t& launches, uint64_t extra_entry_base = 0) {
            Control host{};
            host.traversal.pending = 1;
            uint64_t rounds = 0,
                     batch = std::min(launches, (rows - 1) / lanes.rows + 1);
            while (host.traversal.pending) {
                for (uint64_t launch = 0; launch < batch; ++launch) {
                    checkpoint(cancel);
                    submitted(cugeo_geometry_cuda_cpp_point_region_classification_step(
                        &point_view, &prepared.view, &pass_domain,
                        request->spatial.operation, lanes.rows, work,
                        lanes.storage->address, groups, counts, firsts,
                        extras.entries, extras.regions, extras.capacity,
                        control, c->stream, extra_entry_base));
                    ++stats->kernel_launches;
                    ++telemetry->continuation_launches;
                }
                host = read_classification(c, control, stats, telemetry);
                ++rounds;
                batch = launches = std::min(
                    kPointRegionMaxLaunchesPerCheckpoint, launches * 2);
                require(host.completed <= expected, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                        "point-region classification completion exceeds pass");
            }
            require(host.completed == expected, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "point-region classification pass is incomplete");
            telemetry->maximum_continuation_rounds =
                std::max(telemetry->maximum_continuation_rounds, rounds);
            ++telemetry->point_tiles;
            return host;
        };

        Control pass{};
        // Set when the exact extras do not fit: the multi-match Points are
        // then reclassified and assembled in pages whose extras fit.
        bool paged = false;
        const auto whole_pass = [&] {
            uint64_t launches = 1;
            if (points->wkb) {
                Control host{};
                for (uint64_t offset=0; offset<domain.point_count;) {
                    auto window=prepared;
                    window.domain.point_begin+=offset;
                    point_order=PointOrder{};
                    order_page=SortStorage{};
                    window.domain.point_count=windows.next(window.domain.point_begin,
                                                           domain.point_count-offset);
                    point_view=windows.view;
                    point_order=build_point_order(c,&point_view,window,lanes.rows,order_sort,stats);
                    if (point_order.declined)
                        order_page=order_sort.storage ? std::exchange(order_sort,SortStorage{})
                                                      : point_order_page(c,window.domain.point_count);
                    telemetry->point_order_pages+=point_order.pages;
                    telemetry->point_order_declines+=point_order.declined && !order_page.storage;
                    telemetry->logical_workspace_peak_bytes=std::max(
                        telemetry->logical_workspace_peak_bytes,workspace_bytes());
                    for (uint64_t begin=0; begin<window.domain.point_count;) {
                        const auto rows=order_page.storage
                            ? std::min(order_page.rows,window.domain.point_count-begin)
                            : window.domain.point_count;
                        const auto groups=order_page.storage
                            ? order_point_page(c,&point_view,window,begin,rows,lanes.rows,order_page,stats)
                            : cugeo_geometry_cuda::fragments::PointRegionGroups{};
                        launched(cudaMemsetAsync(&control->next,0,sizeof(control->next),
                                     static_cast<cudaStream_t>(c->stream)),
                                 "point-region classification window rewind failed");
                        host=run_pass(window.domain,order_page.storage ? &groups : point_order.layout(),
                                      result->match_counts+offset,result->first_regions+offset,
                                      rows,offset+begin+rows,launches,offset);
                        if (order_page.storage) ++telemetry->point_order_pages;
                        begin+=rows;
                    }
                    offset+=window.domain.point_count;
                }
                return host;
            }
            return run_pass(domain, point_order.layout(),
                            result->match_counts, result->first_regions,
                            domain.point_count, domain.point_count, launches);
        };
        // Pass one in row pages over the whole domain. The control block's
        // totals, completed Points and extras slots run on across pages; only
        // the group claim counter starts over, as a pass ends with every warp
        // idle. The launch ramp carries across pages; each page ends in one
        // completion read, as the next page is sorted into its storage.
        const auto page_passes = [&] {
            uint64_t launches = 1;
            Control host{};
            for (uint64_t begin = 0; begin < domain.point_count;
                 begin += order_page.rows) {
                const auto rows =
                    std::min(order_page.rows, domain.point_count - begin);
                checkpoint(cancel);
                const auto groups =
                    order_point_page(c, &point_view, prepared, begin, rows,
                                     lanes.rows, order_page, stats);
                launched(cudaMemsetAsync(&control->next, 0,
                                         sizeof(control->next),
                                         static_cast<cudaStream_t>(c->stream)),
                         "point-region classification page rewind failed");
                host = run_pass(domain, &groups, result->match_counts,
                                result->first_regions, rows, begin + rows,
                                launches);
            }
            return host;
        };
        if (evaluate) {
            pass = order_page.storage ? page_passes() : whole_pass();
            // The pass's progress reads drained the stream: the sort pages
            // leave their room to the extras.
            order_sort = SortStorage{};
            const double ratio =
                std::ceil(double(pass.extras) / double(domain.point_count) * 65536.);
            if (ratio > double(index->classification_extras_ratio))
                index->classification_extras_ratio =
                    ratio < 1.0e15 ? uint64_t(ratio) : uint64_t(1.0e15);
            bool rerun = false;
            if (pass.extras > extras.capacity) {
                extras = Extras{};
                // Page passes are not rerun: their extras already took the
                // room the page left.
                if (!order_page.storage) {
                    try {
                        extras = allocate_extras(c, pass.extras);
                        rerun = true;
                    } catch (const Failure& failure) {
                        if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
                    }
                }
                paged = !rerun;
            }
            if (rerun) {
                // Rerun once with the exact extras capacity.
                telemetry->logical_workspace_peak_bytes = std::max(
                    telemetry->logical_workspace_peak_bytes,
                    workspace_bytes());
                checkpoint(cancel);
                submitted(cugeo_geometry_cuda_cpp_point_region_classification_initialize(
                    result->match_counts, result->first_regions,
                    domain.point_count, lanes.storage->address, lanes.rows,
                    control, c->stream));
                stats->kernel_launches += 2;
                pass = whole_pass();
                require(pass.extras <= extras.capacity, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                        "point-region classification extras changed on rerun");
            }
        }
        telemetry->completed_point_rows = domain.point_count;
        // The passes are drained (their progress reads synchronize), so the
        // order and a Point window wider than point_tile rows can go before
        // the multi-match lists are allocated.
        const auto pass_pin_bytes =
            pin_bytes({&scratch, lanes.storage.get(), extras.storage.get(),
                       point_order.storage.get(), order_page.storage.get(),
                       order_sort.storage.get()});
        point_order = PointOrder{};
        order_page = SortStorage{};
        order_sort = SortStorage{};
        windows.shrink();

        Summary summary{};
        if (evaluate) {
            checkpoint(cancel);
            submitted(cugeo_geometry_cuda_cpp_point_region_classification_summarize(
                result->match_counts, domain.point_count, summary_output,
                reduce_scratch, summary_scratch_bytes, c->stream));
            ++stats->primitive_calls;
            download(c, &summary, summary_output, sizeof(summary));
            synchronize(c);
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(summary));
            ++stats->scalar_reads;
            ++telemetry->scalar_reads;
            require(!summary.overflow && summary.matches == pass.updates &&
                        summary.multi_points <= domain.point_count &&
                        summary.multi_matches >= 2 * summary.multi_points &&
                        pass.extras ==
                            summary.multi_matches - summary.multi_points,
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "point-region classification summary mismatch");
        }

        // When the multi-match lists or their compaction do not fit beside
        // the whole pass's extras, the extras go and the lists are paged.
        const auto beside_extras = [&](uint64_t bytes) {
            if (!paged) {
                try {
                    return std::make_unique<Buffer>(c, bytes);
                } catch (const Failure& failure) {
                    if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
                }
                extras = Extras{};
                paged = true;
            }
            return std::make_unique<Buffer>(c, bytes);
        };
        std::unique_ptr<Buffer> compact;
        if (summary.multi_points) {
            const auto multi = summary.multi_points;
            {
                Layout layout;
                const auto multi_points = layout.slot(mul(multi, 8));
                const auto offsets = layout.slot(mul(add(multi, 1), 8));
                const auto regions =
                    layout.slot(mul(summary.multi_matches, 8));
                result->secondary = beside_extras(layout.bytes);
                result->multi_points =
                    at<uint64_t>(*result->secondary, multi_points);
                result->multi_offsets = at<uint64_t>(*result->secondary, offsets);
                result->multi_regions = at<uint64_t>(*result->secondary, regions);
            }
            uint64_t compact_bytes = 0;
            submitted(cugeo_geometry_cuda_cpp_point_region_classification_compact_scratch(
                domain.point_count, multi, &compact_bytes));
            compact = beside_extras(compact_bytes);
            checkpoint(cancel);
            submitted(cugeo_geometry_cuda_cpp_point_region_classification_compact(
                result->match_counts, domain.point_count, result->multi_points,
                multi, selected, result->multi_offsets,
                static_cast<uint8_t*>(compact->address), compact_bytes,
                c->stream));
            stats->primitive_calls += 2;
            uint64_t host_selected = 0, host_total = 0;
            download(c, &host_selected, selected, sizeof(host_selected));
            download(c, &host_total, result->multi_offsets + multi,
                     sizeof(host_total));
            synchronize(c);
            stats->d2h_bytes = add(stats->d2h_bytes, 16);
            stats->scalar_reads += 2;
            telemetry->scalar_reads += 2;
            require(host_selected == multi &&
                        host_total == summary.multi_matches,
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "point-region classification compaction mismatch");
            result->multi_point_count = multi;
            result->multi_match_count = summary.multi_matches;
            checkpoint(cancel);
            if (!paged) {
                submitted(cugeo_geometry_cuda_cpp_point_region_classification_assemble(
                    &prepared.view, result->multi_points,
                    result->multi_offsets, multi, result->first_regions,
                    extras.entries, extras.regions, pass.extras,
                    extras.capacity,
                    cugeo_geometry_cuda::preparation::point_region_y::domain_bits(
                        domain.point_count),
                    0, extras.scratch, extras.scratch_bytes,
                    result->multi_regions, control, c->stream));
                ++stats->primitive_calls;
                ++stats->kernel_launches;
            } else {
                // The pages reread their Points into windows of at most
                // point_tile rows, admitted before the extras that fit beside.
                if (!windows.loaded)
                    windows.prepare(domain.point_begin, domain.point_count);
                extras = fitting_extras(c, pass.extras, true);
                telemetry->logical_workspace_peak_bytes = std::max(
                    telemetry->logical_workspace_peak_bytes,
                    add(workspace_bytes(), compact->logical_bytes));
                uint64_t launches = 1;
                for (uint64_t first = 0; first < multi;) {
                    checkpoint(cancel);
                    submitted(cugeo_geometry_cuda_cpp_point_region_classification_page(
                        result->multi_points, result->multi_offsets, multi,
                        first, extras.capacity, page_words, c->stream));
                    ++stats->kernel_launches;
                    uint64_t page[4] = {};
                    download(c, page, page_words, sizeof(page));
                    synchronize(c);
                    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(page));
                    ++stats->scalar_reads;
                    ++telemetry->scalar_reads;
                    const auto end = page[0], base = page[1];
                    if (end == first) {
                        // This Point alone needs more extras than fit.
                        extras = Extras{};
                        extras = allocate_extras(c, page[2], true);
                        continue;
                    }
                    const auto count = end - first;
                    auto page_domain = domain;
                    page_domain.point_begin = add(domain.point_begin, base);
                    page_domain.point_count = page[3] - base + 1;
                    submitted(cugeo_geometry_cuda_cpp_point_region_classification_initialize(
                        nullptr, nullptr, 0, lanes.storage->address,
                        lanes.rows, control, c->stream));
                    ++stats->kernel_launches;
                    Control page_pass{};
                    for (uint64_t offset=0; offset<count;) {
                        const auto rows=windows.next(page_domain.point_begin,count-offset,
                                                     result->multi_points+first+offset,domain.point_begin);
                        point_view=windows.view;
                        submitted(cugeo_geometry_cuda_cpp_point_region_classification_page_layout(
                            result->multi_points+first+offset,rows,base,
                            point_region_group_capacity(rows,lanes.rows),
                            result->match_counts,result->first_regions,
                            extras.order,extras.starts,extras.groups,c->stream));
                        ++stats->kernel_launches;
                        launched(cudaMemsetAsync(&control->next,0,sizeof(control->next),
                                     static_cast<cudaStream_t>(c->stream)),
                                 "point-region classification selected-window rewind failed");
                        const cugeo_geometry_cuda::fragments::PointRegionGroups layout{
                            extras.order,extras.starts,extras.groups,nullptr};
                        page_pass=run_pass(page_domain,&layout,result->match_counts+base,
                                           result->first_regions+base,rows,offset+rows,launches);
                        offset+=rows;
                    }
                    require(page_pass.extras <= extras.capacity,
                            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "point-region classification page extras changed");
                    checkpoint(cancel);
                    submitted(cugeo_geometry_cuda_cpp_point_region_classification_assemble(
                        &prepared.view, result->multi_points + first,
                        result->multi_offsets + first, count,
                        result->first_regions, extras.entries, extras.regions,
                        page_pass.extras, extras.capacity,
                        cugeo_geometry_cuda::preparation::point_region_y::domain_bits(
                            page_domain.point_count),
                        base, extras.scratch, extras.scratch_bytes,
                        result->multi_regions, control, c->stream));
                    ++stats->primitive_calls;
                    ++stats->kernel_launches;
                    read_classification(c, control, stats, telemetry);
                    first = end;
                }
            }
        }

        checkpoint(cancel);
        // A paged assembly reclassified only multi Points: the whole pass
        // holds the domain's traversal totals. Without multi-match Points no
        // kernel wrote the control after the pass's last progress read, and
        // the summary read drained the stream, so the pass is current too.
        const bool reread = !paged && (!evaluate || summary.multi_points);
        const auto host =
            reread ? read_classification(c, control, stats, telemetry, &drain)
                   : pass;
        if (!reread) drain.settled();
        require(host.traversal.matches == summary.matches, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "point-region classification match telemetry mismatch");
        const auto& first_pass = host.traversal;
        stats->candidate_pairs = first_pass.candidates;
        stats->refinement_pairs = first_pass.refinements;
        stats->matched_pairs = first_pass.matches;
        stats->edge_visits = host.traversal.edge_visits;
        stats->edge_skips = host.traversal.edge_skips;
        stats->output_count = result->length;
        stats->reused_index = 1;
        telemetry->candidate_pairs = first_pass.candidates;
        telemetry->refinement_pairs = first_pass.refinements;
        telemetry->exact_match_pairs = summary.matches;
        telemetry->edge_visits = host.traversal.edge_visits;
        telemetry->edge_skips = host.traversal.edge_skips;
        telemetry->aggregate_updates = host.updates;
        telemetry->kernel_launches = stats->kernel_launches;
        telemetry->logical_workspace_peak_bytes = std::max(
            telemetry->logical_workspace_peak_bytes,
            add(workspace_bytes(), compact ? compact->logical_bytes : 0));
        telemetry->physical_workspace_peak_bytes = std::max(
            {stats->scratch_bytes, pass_pin_bytes,
             pin_bytes({&scratch, lanes.storage.get(), extras.storage.get(),
                        compact.get()})});
        stats->scratch_bytes = std::max(stats->scratch_bytes,
                                        telemetry->physical_workspace_peak_bytes);
        stats->primitive_scratch_bytes =
            std::max(stats->primitive_scratch_bytes,
                     std::max({summary_scratch_bytes, extras.scratch_bytes,
                               compact ? compact->logical_bytes : 0}));
        stats->retained_bytes = retained_bytes(
            index, {result->buffer.get(), result->secondary.get()});
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes({&scratch, lanes.storage.get(),
                                          extras.storage.get(),
                                          compact.get()});
        stats->observed_peak = c->observed_residency();
        record_index_reuse(index);
        *out = result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
