// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuda_cpp_internal.hpp"
#include "wkb_operand.hpp"
#include "../fragments/query.h"

namespace cugeo_geometry_cuda::cuda_cpp {
// Views retain source row IDs; local() instead exposes a zero-based batch.
// Native Points are one window. WKB Points decode in windows of `window_rows`,
// chosen at the first size(): the remaining rows when their workspace fits
// half the room measured then, else the share of them that half holds, never
// below point_tile. The room leaves out `reserved`, the bytes the caller
// admits after the first window; the Point order and lanes sized after it keep
// the other half. A window that does not fit is halved for the rest of the
// call, down to point_tile.
struct PointWindows {
    Context* context;
    cugeo_geometry_cuda_stats* stats;
    Geometry* source;
    Geometry* companion;
    uint64_t companion_row;
    std::unique_ptr<Geometry> retained_companion;
    OperandWorkspace workspace;
    Operands operands;
    uint64_t selection_bias=0;
    std::unique_ptr<Buffer> translated;
    cugeo_geometry_cuda_rt_points view;
    cugeo_geometry_cuda_diagnostic diagnostic{};
    uint64_t loaded_first=0, loaded_count=0, window_rows=0, reserved=0;
    bool loaded=false;

    PointWindows(Context* c, cugeo_geometry_cuda_stats* s, Geometry* g, uint64_t bias=0,
                 Geometry* other=nullptr, uint64_t other_row=0)
        : context(c), stats(s), source(g), companion(other), companion_row(other_row),
          operands(c, s), selection_bias(bias), view(operands.states(g)) {}

    uint64_t size(uint64_t remaining) {
        if (!source->wkb || !remaining) return remaining;
        if (!window_rows) {
            const auto room=context->cap(0);
            const auto half=(room-std::min(room,reserved))/2;
            const auto need=point_window_bytes(context,remaining,source->row_labels()!=nullptr);
            window_rows=std::max(context->options.point_tile,need<=half ? remaining
                : uint64_t(double(remaining)*double(half)/double(need)));
        }
        return std::min(window_rows,remaining);
    }
    void admit(uint64_t first, uint64_t count) {
        operands.admit(source, count, nullptr, first);
    }
    void load(uint64_t first, uint64_t count, const uint64_t* selected = nullptr,
              uint64_t selected_base = 0) {
        if (!selected && loaded && first==loaded_first && count==loaded_count) return;
        loaded=false;
        if (source->wkb && operands.owned[0])
            workspace.output=std::move(operands.owned[0]->buffer);
        Drain drain{context};
        const auto bias=selected_base ? selected_base : selection_bias;
        if (source->wkb && bias)
            OperandWorkspace::get(context,translated,mul(std::max(workspace.rows,count),8));
        if (selected && bias && source->wkb) {
            launched(cugeo_geometry_cuda_cpp_query_selection(selected, count, bias, nullptr,
                         static_cast<uint64_t*>(translated->address), context->stream),
                     "Point window row translation failed");
            ++stats->kernel_launches;
            selected = static_cast<const uint64_t*>(translated->address);
        }
        auto* points = source;
        auto* other = retained_companion ? retained_companion.get() : companion;
        const auto other_row=retained_companion && region_view.operand_rows.keys ? 0 : companion_row;
        const bool pending=operands.used!=0;
        operands.window(points, other, count, first, other_row, 0, nullptr, CUGEO_GEOMETRY_CUDA_POINT, selected, pending,
                        source->wkb ? &workspace : nullptr, CUGEO_GEOMETRY_CUDA_REGION, count);
        view = operands.points(points);
        if (other && !retained_companion) {
            region_view=operands.zones(other);
            region_family_mask=other->family_mask;
            // A present coordinate proves the scalar Region was demanded.
            // A skipped or empty Region must remain demand-dependent.
            if (companion->wkb && other->kind==CUGEO_GEOMETRY_CUDA_REGION && other->vertices)
                retained_companion=std::move(operands.owned[operands.used-1]);
        }
        loaded_first=first; loaded_count=count; loaded=!selected;
        drain.settled();
    }
    // Loads the window of size(remaining) rows at `first` and returns its rows.
    uint64_t next(uint64_t first,uint64_t remaining,const uint64_t* selected=nullptr,
                  uint64_t selected_base=0) {
        for (;;) {
            const auto rows=size(remaining);
            try {
                load(first,rows,selected,selected_base);
                return rows;
            } catch (const Failure& failure) {
                if (failure.status!=CUGEO_GEOMETRY_CUDA_CAPACITY || window_rows<=context->options.point_tile) throw;
            }
            release();
            window_rows=std::max(context->options.point_tile,window_rows/2);
        }
    }
    void prepare(uint64_t first,uint64_t count) {
        if (source->wkb && count) next(first,count);
    }
    // Releases a window of more than point_tile rows; later windows hold
    // point_tile rows.
    void shrink() {
        if (!source->wkb || window_rows<=context->options.point_tile) return;
        release();
        window_rows=context->options.point_tile;
    }
    void release() {
        operands=Operands(context,stats);
        translated.reset();
        workspace=OperandWorkspace{};
        retained_companion.reset();
        region_view={};
        region_family_mask=0;
        loaded=false;
    }
    cugeo_geometry_cuda_rt_points local(uint64_t first, uint64_t count) {
        load(first, count);
        auto batch = view;
        batch.rows = count;
        if (batch.operand_rows.keys) {
            batch.operand_rows.first += first;
        } else {
            batch.coordinates += first * 4;
            batch.states += first;
            batch.dimensions += first;
            if (batch.row_srid) batch.row_srid += first;
        }
        return batch;
    }
    static int batch(void* self, uint64_t first, uint64_t count, cugeo_geometry_cuda_rt_points* out) noexcept {
        auto& owner = *static_cast<PointWindows*>(self);
        owner.diagnostic = {};
        return guarded(&owner.diagnostic, [&] {
            if (count) *out = owner.local(first, count);
            else owner.release();
        });
    }
    cugeo_geometry_cuda_rt_zones region_view{};
    uint32_t region_family_mask=0;
    static int room(void* self, uint64_t* bytes) noexcept {
        auto& owner=*static_cast<PointWindows*>(self);
        owner.diagnostic={};
        return guarded(&owner.diagnostic,[&] {
            *bytes=owner.context->execution().memory_cap;
        });
    }
};
}
