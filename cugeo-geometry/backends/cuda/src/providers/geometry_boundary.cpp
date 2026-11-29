// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_boundary.hpp"
#include "../device/geometry_boundary.h"
#include "../geometry/zones_view.h"
#include "region_union_workspace.hpp"

#include <exception>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
void check_rows(boundary::Control control) {
    if (control.unsupported!=UINT64_MAX || control.capacity!=UINT64_MAX) {
        const bool unsupported=control.unsupported!=UINT64_MAX;
        char message[160]{};
        std::snprintf(message,sizeof(message),"boundary of row %llu: %s",
            static_cast<unsigned long long>(unsupported ? control.unsupported : control.capacity),
            unsupported ? "only XY Point, Polygon, MultiPolygon, empty and singleton LineString are supported"
                        : "ring or vertex count exceeds UInt32");
        throw Failure(unsupported ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : CUGEO_GEOMETRY_CUDA_CAPACITY,message);
    }
}
}
std::unique_ptr<Geometry> derive_boundary(Context* c,const cugeo_geometry_cuda_cpp_function_source& source,
    const cugeo_geometry_cuda_geometry_identity& id,cugeo_geometry_cuda_stats* stats) {
    auto column=geometry::column_of(source.zones);
    if (!source.region) {
        column={};column.states=source.points.states;column.dimensions=source.points.dimensions;
        column.operand_rows=source.points.operand_rows;
    }
    const boundary::Source in{column,source.selected,source.rows,!source.region};
    const auto rows=source.rows;
    if (!source.region) {
        Buffer scratch(c,sizeof(uint64_t));
        auto output=std::make_unique<Geometry>();
        Layout layout;
        const auto co=layout.slot(mul(rows,32)),st=layout.slot(rows),di=layout.slot(rows);
        std::exception_ptr unavailable;
        try {
            output->buffer=std::make_unique<Buffer>(c,layout.bytes);
        } catch (const Failure& failure) {
            if (failure.status!=CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
            unavailable=std::current_exception();
        }
        auto* b=output->buffer.get();
        uint64_t unsupported=UINT64_MAX;
        ContextWorkspace workspace(c,stats);
        Counted counted{workspace,stats};
        Drain drain{c};
        launched(boundary::points(in,b ? at<double>(*b,co) : nullptr,
            b ? at<uint8_t>(*b,st) : nullptr,b ? at<uint8_t>(*b,di) : nullptr,
            at<uint64_t>(scratch,0),workspace),"boundary Point write failed");
        workspace.download(&unsupported,at<uint64_t>(scratch,0),sizeof(unsupported));
        drain.settled();
        const bool present=!(unsupported&boundary::kAbsent);
        const uint64_t row=unsupported&~boundary::kAbsent;
        check_rows({row==~boundary::kAbsent ? UINT64_MAX : row,UINT64_MAX,{}});
        if (unavailable) std::rethrow_exception(unavailable);
        output->kind=CUGEO_GEOMETRY_CUDA_POINT;output->rows=rows;output->vertices=rows;output->identity=id;
        output->family_mask=CUGEO_GEOMETRY_CUDA_FAMILY_POINT;output->axes_mask=rows ? CUGEO_GEOMETRY_CUDA_AXES_MASK_XY : 0;
        output->present_family_mask=present ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT : 0u;
        output->present_axes_mask=present ? CUGEO_GEOMETRY_CUDA_AXES_MASK_XY : 0u;
        output->allocation_evidence=c->owned_evidence();
        output->points={at<double>(*b,co),at<uint8_t>(*b,st),at<uint8_t>(*b,di),rows,identity(id)};
        stats->scratch_bytes=add(stats->scratch_bytes,scratch.bytes);
        return output;
    }
    struct Packet { boundary::Counts totals; boundary::Control control; } packet{};
    Buffer scratch(c,add(mul(add(rows,1),sizeof(boundary::Counts)),sizeof(boundary::Control)));
    auto* counts=at<boundary::Counts>(scratch,0);
    auto* control=reinterpret_cast<boundary::Control*>(counts+rows+1);
    ContextWorkspace workspace(c,stats);
    Counted counted{workspace,stats};
    {
        Drain drain{c};
        launched(boundary::count(in,counts,control,workspace),"boundary count failed");
        launched(boundary::scan(counts,rows,workspace),"boundary scan failed");
        workspace.download(&packet,counts+rows,sizeof(packet));
        drain.settled();
    }
    check_rows(packet.control);
    require(packet.totals.bytes<=uint64_t(INT64_MAX),CUGEO_GEOMETRY_CUDA_CAPACITY,"boundary WKB exceeds Int64");
    cugeo_geometry_cuda_cpp_wkb_view view{};
    view.rows=rows;view.offsets_bytes=mul(add(rows,1),8);view.payload_bytes=packet.totals.bytes;
    view.states_bytes=view.dimensions_bytes=view.families_bytes=rows;
    Layout layout;
    const auto off=layout.slot(view.offsets_bytes),pay=layout.slot(view.payload_bytes),
        st=layout.slot(rows),di=layout.slot(rows),fa=layout.slot(rows);
    auto storage=std::make_unique<Buffer>(c,layout.bytes);
    view.offsets=at<int64_t>(*storage,off);view.payload=at<uint8_t>(*storage,pay);
    view.states=at<uint8_t>(*storage,st);view.dimensions=at<uint8_t>(*storage,di);
    view.families=at<uint8_t>(*storage,fa);
    Buffer ring_bytes(c,mul(packet.totals.rings,8));
    {
        Drain drain{c};
        launched(boundary::write(in,counts,packet.totals,view,at<uint64_t>(ring_bytes,0),workspace),
            "boundary WKB write failed");
        drain.retire();
    }
    packet.control.summary.payload_bytes=packet.totals.bytes;
    packet.control.summary.vertices=packet.totals.vertices;
    auto output=std::make_unique<Geometry>(std::move(storage),view,packet.control.summary,id);
    stats->scratch_bytes=add(stats->scratch_bytes,ring_bytes.bytes);
    stats->scratch_bytes=add(stats->scratch_bytes,add(scratch.bytes,workspace.scratch_peak()));
    return output;
}
}
