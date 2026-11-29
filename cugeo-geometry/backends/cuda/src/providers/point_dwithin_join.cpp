// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the CUDA C++ provider of the keyless Point x Point ST_DWithin join
// (contracts/point-dwithin-join.md): the immutable point grid (mode and cell
// size choice, build, retained storage) and the join cursor (radius/CRS
// guards, probe tiling, page fit, the partial split of one probe across
// pages, continuation and cancellation checkpoints).
// Does not own: public validation and handle lifetime
// (api/point_dwithin_join.cpp) or the kernels (device/point_dwithin_join.cu).
#include "fragment_internal.hpp"

#include "../device/point_dwithin_join.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

// Grid Points lie within 2^30 cells of the origin on each axis (cell keys
// then fit 32 bits per axis), and a cell is a little wider than the radius,
// so every match lies in the 3x3 neighbourhood of its probe's cell despite
// the rounding of the cell coordinates. The squared distance underflows for
// gaps below about 2^-537, so a cell is never narrower than kMinimumCell: a
// measured match is then within sqrt(r^2 + 2^-1072)(1 + 2^-50) per axis,
// inside one cell.
constexpr double kCellsPerSpan = 1073741824.0;  // 2^30
constexpr double kCellMargin = 1.0 + 1.0 / 1024.0;
constexpr double kMinimumCell = 0x1p-499;
constexpr uint64_t kMaximumTileRows = uint64_t{1} << 20;

struct HostCharge {
    Context* owner;
    uint64_t bytes = 0;
    HostCharge(Context* c, uint64_t n) : owner(c) {
        c->reserve_host(n, "point DWithin join metadata exceeds host budget");
        bytes = n;
    }
    ~HostCharge() { owner->release_host(bytes); }
    HostCharge(const HostCharge&) = delete;
    HostCharge& operator=(const HostCharge&) = delete;
};

struct PointGrid {
    HostCharge charge;
    std::unique_ptr<Buffer> buffer;
    cugeo_geometry_cuda_point_grid_view view{};
    cugeo_geometry_cuda_point_grid_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_grid_info);
    int32_t srid_min = 0, srid_max = 0;
    bool radius_valid = false;
    explicit PointGrid(Context* c) : charge(c, sizeof(PointGrid)) {}
};

struct PointDwithinCursor {
    Operands operands;
    HostCharge charge;
    PointGrid* grid;
    Geometry* probe;
    cugeo_geometry_cuda_rt_points probe_view{};
    cugeo_geometry_cuda_point_dwithin_join_request request;
    void* cancel;
    std::unique_ptr<Buffer> control_buffer;
    std::unique_ptr<Buffer> scratch;
    cugeo_geometry_cuda_point_dwithin_control* control = nullptr;
    uint64_t tile_capacity = 0, tile = 0, scratch_bytes = 0;
    uint64_t done = 0, skip = 0;  // continuation: probes completed, candidates of the next
    uint64_t window_end = 0;
    uint32_t state = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    PointDwithinCursor(Context* c, PointGrid* g, Geometry* p,
                       const cugeo_geometry_cuda_point_dwithin_join_request& r, void* token)
        : charge(c, sizeof(PointDwithinCursor)), grid(g), probe(p), request(r), cancel(token) {}
};

cugeo_geometry_cuda_point_grid_scan scan(Context *c, const cugeo_geometry_cuda_rt_points &points, uint64_t first, uint64_t count,
                           bool coordinates, Buffer &control, cugeo_geometry_cuda_stats *stats) {
    cugeo_geometry_cuda_point_grid_scan host{};
    if (!count) return host;
    auto* device = static_cast<cugeo_geometry_cuda_point_grid_scan*>(control.address);
    submitted(cugeo_geometry_cuda_cpp_point_grid_scan(&points, first, count, coordinates, device, c->stream));
    ++stats->kernel_launches;
    download(c, &host, device, sizeof(host));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
    ++stats->scalar_reads;
    return host;
}

double span_of(const cugeo_geometry_cuda_point_grid_scan& facts) {
    double span = 0;
    std::memcpy(&span, &facts.span_bits, sizeof(span));
    return span;
}

template <class T>
void destroy_in_context(Context* c, T* resource) {
    CUcontext previous = nullptr;
    cuCtxGetCurrent(&previous);
    cuCtxSetCurrent(c->context);
    int device = 0, independent = 0;
    cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal, 1, &device, &independent);
    delete resource;
    cugeo_geometry_cuda_cpp_runtime_binding(device, independent, nullptr, nullptr);
    cuCtxSetCurrent(previous);
}

}  // namespace

cugeo_geometry_cuda_status point_grid_prepare(void* context, void* geometry,
                                const cugeo_geometry_cuda_point_grid_request* request, void** out,
                                cugeo_geometry_cuda_point_grid_info* info, cugeo_geometry_cuda_stats* stats,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* points = static_cast<Geometry*>(geometry);
        Scope scope(c);
        submitted(cugeo_geometry_cuda_cpp_point_dwithin_ready());
        const auto &radius = request->radius;
        const double r = radius.scalar_value;
        const bool coordinates = radius.scalar_validity && !std::isnan(r) && !(r < 0);
        Operands operands(c, stats);
        const auto authority = operands.states(points);
        operands.rows(points, coordinates ? request->row_count : 0, nullptr, request->first_row, 1,
                      static_cast<CUstream>(c->stream));
        const auto points_view=operands.points(points);
        require(points->kind == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "point grid requires a Point geometry");
        auto grid = std::make_unique<PointGrid>(c);
        Drain drain{c};
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);

        Buffer control(c, sizeof(cugeo_geometry_cuda_point_grid_scan));
        const auto facts = scan(c, coordinates ? points_view : authority, request->first_row,
                                request->row_count, coordinates, control, stats);
        grid->radius_valid = radius.scalar_validity != 0;
        grid->srid_min = int32_t(facts.srid_min_key^0x80000000u);
        grid->srid_max = int32_t(facts.srid_max_key^0x80000000u);
        uint32_t mode = CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_NONE;
        uint64_t active = 0;
        double cell = 0;
        if (grid->radius_valid && !std::isnan(r) && !(r < 0)) {
            if (r >= double(FLT_MAX)) {
                mode = CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_ALL;
                active = facts.nonempty;
            } else {
                mode = CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_CELLS;
                active = facts.finite;
                cell = std::max({r * kCellMargin, span_of(facts) / kCellsPerSpan,
                                 kMinimumCell});
            }
            if (!active) mode = CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_NONE;
        }
        if (mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_NONE) active = 0;

        if (active) {
            Layout layout;
            const auto keys = layout.slot(mul(active, 8));
            const auto rows = layout.slot(mul(active, 8));
            const auto xy = layout.slot(mul(active, 16));
            grid->buffer = std::make_unique<Buffer>(c, layout.bytes);
            uint64_t sort_bytes = 0;
            submitted(cugeo_geometry_cuda_cpp_point_grid_sort_bytes(request->row_count, &sort_bytes));
            Buffer sort(c, sort_bytes);
            submitted(cugeo_geometry_cuda_cpp_point_grid_build(
                &points_view, request->first_row, request->row_count, mode, cell, active,
                sort.address, sort_bytes, at<uint64_t>(*grid->buffer, keys),
                at<uint64_t>(*grid->buffer, rows), at<double>(*grid->buffer, xy), c->stream));
            stats->kernel_launches += 2;
            ++stats->primitive_calls;
            stats->primitive_scratch_bytes = sort_bytes;
            synchronize(c);  // the sort scratch is released on return
            grid->view.keys = at<uint64_t>(*grid->buffer, keys);
            grid->view.rows = at<uint64_t>(*grid->buffer, rows);
            grid->view.xy = at<double>(*grid->buffer, xy);
        }
        grid->view.active = active;
        grid->view.cell = cell;
        grid->view.radius = r;
        grid->view.mode = mode;

        auto& published = grid->info;
        published.mode = mode;
        published.first_row = request->first_row;
        published.row_count = request->row_count;
        published.nonnull_rows = facts.nonnull;
        published.active_rows = active;
        published.cell_size = cell;
        published.retained_device_bytes = grid->buffer ? grid->buffer->bytes : 0;
        *info = published;
        stats->retained_bytes = published.retained_device_bytes;
        stats->output_count = active;
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();
        *out = grid.release();
    });
}

void point_grid_destroy(void* context, void* resource) noexcept {
    destroy_in_context(static_cast<Context*>(context), static_cast<PointGrid*>(resource));
}

cugeo_geometry_cuda_status point_dwithin_join_cursor_create(void* context, void* grid_resource,
                                              void* probe_resource,
                                              const cugeo_geometry_cuda_point_dwithin_join_request* request,
                                              void* cancel, void** out, uint32_t* state,
                                              cugeo_geometry_cuda_stats* stats,
                                              cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* grid = static_cast<PointGrid*>(grid_resource);
        auto* probe = static_cast<Geometry*>(probe_resource);
        Scope scope(c);
        submitted(cugeo_geometry_cuda_cpp_point_dwithin_ready());
        Operands operands(c, stats);
        const auto probe_view = operands.states(probe);
        require(operands.kind(probe) == CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "point DWithin join requires a Point probe geometry");
        auto cursor = std::make_unique<PointDwithinCursor>(c, grid, probe, *request, cancel);
        cursor->operands = std::move(operands);
        cursor->probe_view=probe_view;
        Drain drain{c};
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);

        cursor->control_buffer = std::make_unique<Buffer>(
            c, std::max(sizeof(cugeo_geometry_cuda_point_dwithin_control), sizeof(cugeo_geometry_cuda_point_grid_scan)));
        cursor->control =
            static_cast<cugeo_geometry_cuda_point_dwithin_control*>(cursor->control_buffer->address);
        // Strict NULL first: a NULL radius, or no non-NULL Point on either
        // side, evaluates no pair and raises nothing.
        if (grid->radius_valid && grid->info.nonnull_rows) {
            const auto facts = scan(c, probe_view, request->first_row, request->row_count, false,
                                    *cursor->control_buffer, stats);
            checkpoint(cancel);
            if (facts.nonnull) {
                require(!(grid->view.radius < 0), CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
                        "Tolerance cannot be less than zero\n");
                const auto probe_min=int32_t(facts.srid_min_key^0x80000000u);
                const auto probe_max=int32_t(facts.srid_max_key^0x80000000u);
                if (grid->srid_min != grid->srid_max || probe_min != probe_max || grid->srid_min != probe_min) {
                    auto grid_label=grid->srid_min,probe_label=probe_max;
                    if (grid_label==probe_label) { grid_label=grid->srid_max;probe_label=probe_min; }
                    const bool grid_left = request->grid_side == CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT;
                    char message[256];
                    std::snprintf(message, sizeof(message),
                                  "LWGEOM_dwithin: Operation on mixed SRID geometries "
                                  "(Point, %d) != (Point, %d)",
                                  grid_left ? grid_label : probe_label,
                                  grid_left ? probe_label : grid_label);
                    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
                }
            }
        }
        if (!request->row_count || grid->view.mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_NONE) {
            cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        } else {
            // Probe tiles: as many probes as the device budget admits, up to
            // kMaximumTileRows; a smaller tile only adds passes.
            auto tile = std::min(request->row_count, kMaximumTileRows);
            if (probe->wkb)
                tile = std::min(tile, c->options.point_tile);
            for (;;) {
                uint64_t bytes = 0;
                submitted(cugeo_geometry_cuda_cpp_point_dwithin_scratch_bytes(tile, &bytes));
                try {
                    cursor->scratch = std::make_unique<Buffer>(c, bytes);
                    cursor->scratch_bytes = bytes;
                    break;
                } catch (const Failure& failure) {
                    if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY || tile == 1) throw;
                    tile = std::max<uint64_t>(1, tile / 2);
                }
            }
            cursor->tile_capacity = tile;
            cursor->tile = tile;
        }
        stats->retained_bytes = pin_bytes({cursor->operands.buffer(0), cursor->operands.buffer(1),
                                           cursor->control_buffer.get(), cursor->scratch.get()});
        stats->scratch_bytes = stats->retained_bytes;
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();
        *state = cursor->state;
        *out = cursor.release();
    });
}

void point_dwithin_join_cursor_destroy(void* context, void* resource) noexcept {
    destroy_in_context(static_cast<Context*>(context),
                       static_cast<PointDwithinCursor*>(resource));
}

cugeo_geometry_cuda_status point_dwithin_join_cursor_next(void* context, void* resource, uint64_t capacity,
                                            void** out, uint32_t* state,
                                            cugeo_geometry_cuda_point_dwithin_join_cursor_info* delta,
                                            cugeo_geometry_cuda_stats* stats,
                                            cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    auto* c = static_cast<Context*>(context);
    auto* cursor = static_cast<PointDwithinCursor*>(resource);
    bool started = false;
    const auto result_status = guarded(diagnostic, [&] {
        Scope scope(c);
        require(cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED && cursor->state != CUGEO_GEOMETRY_CUDA_CURSOR_FAILED,
                cursor->status,
                "point DWithin join cursor is terminal; complete output is unavailable");
        const bool done = cursor->state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_PAIRS, done ? 0 : capacity);
        Drain drain{c};
        checkpoint(cursor->cancel);

        const bool grid_left = cursor->request.grid_side == CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT;
        auto* left = static_cast<uint64_t*>(result->values);
        auto* right = reinterpret_cast<uint64_t*>(result->counts);
        const auto& grid = cursor->grid->view;
        const auto* probe = &cursor->probe_view;
        const auto first = cursor->request.first_row;
        const auto count = cursor->request.row_count;
        uint64_t fill = 0, completed = 0;
        cugeo_geometry_cuda_point_dwithin_control host{};
        // The last read retires the drain: nothing is queued after it.
        const auto read = [&](bool last = false) {
            download(c, &host, cursor->control, sizeof(host));
            if (last)
                drain.retire();
            else
                synchronize(c);
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
            ++stats->scalar_reads;
        };
        static constexpr cugeo_geometry_cuda_point_dwithin_control zero{};
        while (!done && fill < capacity && cursor->done < count) {
            checkpoint(cursor->cancel);
            auto rows = std::min(count - cursor->done, cursor->tile);
            if (cursor->probe->wkb) {
                if (cursor->done == cursor->window_end) {
                    auto *source = cursor->probe;
                    Geometry *absent = nullptr;
                    cursor->operands.stats = stats;
                    const auto loaded =
                        cursor->operands.window(source, absent, rows, first + cursor->done, 0, 0, &started,
                                                CUGEO_GEOMETRY_CUDA_POINT, nullptr, true);
                    cursor->probe_view = cursor->operands.points(source);
                    cursor->window_end = cursor->done + loaded;
                }
                rows = std::min(rows, cursor->window_end - cursor->done);
            }
            if (!started) {
                started = true;
                upload(c, cursor->control, &zero, sizeof(zero));
            }
            const auto room = capacity - fill;
            submitted(cugeo_geometry_cuda_cpp_point_dwithin_count(&grid, probe, first + cursor->done, rows,
                                                    cursor->skip, room,
                                                    cursor->scratch->address,
                                                    cursor->scratch_bytes, cursor->control,
                                                    c->stream));
            stats->kernel_launches += 2;
            ++stats->primitive_calls;
            read();
            require(host.fit <= rows && host.fit_pairs <= room, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "point DWithin join page fit invariant failed");
            const auto fit = host.fit;
            if (fit) {
                uint64_t* grid_out = (grid_left ? left : right) + fill;
                uint64_t* probe_out = (grid_left ? right : left) + fill;
                submitted(cugeo_geometry_cuda_cpp_point_dwithin_emit(&grid, probe, first + cursor->done, fit,
                                                       cursor->skip, cursor->scratch->address,
                                                       grid_out, probe_out, c->stream));
                ++stats->kernel_launches;
                fill += host.fit_pairs;
                cursor->done += fit;
                completed += fit;
                cursor->skip = 0;
            }
            if (fit == rows) {
                cursor->tile = std::min(cursor->tile_capacity, cursor->tile * 2);
                continue;
            }
            // The next probe's matches exceed the room left: split it.
            cursor->tile = std::max<uint64_t>(1, std::min(cursor->tile_capacity, fit * 2));
            const auto rest = capacity - fill;
            if (rest) {
                uint64_t* grid_out = (grid_left ? left : right) + fill;
                uint64_t* probe_out = (grid_left ? right : left) + fill;
                submitted(cugeo_geometry_cuda_cpp_point_dwithin_emit_partial(
                    &grid, probe, first + cursor->done, cursor->skip, rest, grid_out, probe_out,
                    cursor->control, c->stream));
                ++stats->kernel_launches;
                read();
                require(host.partial_pairs <= rest && host.partial_next <= host.partial_total &&
                            host.partial_next >= cursor->skip,
                        CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "point DWithin join partial invariant failed");
                fill += host.partial_pairs;
                cursor->skip = host.partial_next;
                if (host.partial_next == host.partial_total) {
                    ++cursor->done;
                    ++completed;
                    cursor->skip = 0;
                }
            }
            break;
        }
        if (!done) {
            read(true);
            checkpoint(cursor->cancel);
        }
        if (cursor->done == count) cursor->state = CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        result->length = fill;
        stats->candidate_pairs = host.candidates;
        stats->refinement_pairs = host.candidates;
        stats->matched_pairs = fill;
        stats->output_count = fill;
        stats->retained_bytes =
            pin_bytes({cursor->operands.buffer(0), cursor->operands.buffer(1), cursor->control_buffer.get(),
                       cursor->scratch.get(), result->buffer.get()});
        stats->context_owned_device_bytes = c->owned;
        stats->observed_peak = c->observed_residency();
        delta->completed_probe_rows = completed;
        delta->emitted_rows = fill;
        delta->candidate_pairs = host.candidates;
        *out = result.release();
    });
    if (result_status && (started || result_status == CUGEO_GEOMETRY_CUDA_CANCELLED)) {
        cursor->state =
            result_status == CUGEO_GEOMETRY_CUDA_CANCELLED ? CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED : CUGEO_GEOMETRY_CUDA_CURSOR_FAILED;
        cursor->status = result_status;
    }
    *state = cursor->state;
    return result_status;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
