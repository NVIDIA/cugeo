// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_operand.hpp"
#include "pair_rows.hpp"
#include "../geometry/region_layout.h"

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
const uint8_t *operand_states(const Geometry *g) {
    return g->wkb ? g->wkb->view.states : g->kind == CUGEO_GEOMETRY_CUDA_POINT ? g->points.states : g->zones.states;
}
uint64_t operand_storage(uint64_t rows,bool region,bool mapped,bool labels) {
    Layout output;
    output.slot(region ? 0 : mul(rows,32));
    output.slot(rows);
    output.slot(rows);
    output.slot(mapped ? mul(rows,8) : 0);
    output.slot(labels ? mul(rows,4) : 0);
    if (region) {
        output.slot(rows);
        output.slot(mul(add(rows,1),8));
    }
    return output.bytes;
}
uint64_t operand_work(Context* c,uint64_t rows,bool region,bool failures=true) {
    uint64_t scan=0,reduce=0;
    if (region) launched(cugeo_geometry_cuda_cpp_wkb_scan_scratch(add(rows,1),&scan,c->stream),"operand scan sizing failed");
    if (failures) launched(cugeo_geometry_cuda_cpp_wkb_failure_scratch(rows,&reduce,c->stream),"operand reduction sizing failed");
    Layout work;
    work.slot(add(region ? mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_wkb_counts)) : 0,
                  sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata)));
    work.slot(rows);
    work.slot(scan);
    work.slot(reduce);
    return work.bytes;
}
} // namespace
uint64_t point_window_bytes(Context* c,uint64_t rows,bool labels) {
    const auto n=add(rows,1);
    uint64_t sort=0;
    launched(cugeo_geometry_cuda_cpp_wkb_operand_sort(nullptr,nullptr,n,nullptr,&sort,c->stream,nullptr),
             "operand sort sizing failed");
    Layout demand;
    demand.slot(mul(n,8));
    demand.slot(mul(n,8));
    demand.slot(sort);
    demand.slot(8);
    return add(demand.bytes,add(operand_work(c,n,false),operand_storage(n,false,true,labels)));
}
bool certified_points(const Geometry& g,cugeo_geometry_cuda_geometry_kind required) {
    const auto mask=g.wkb->summary.families();
    const auto kind=cugeo_geometry_cuda_geometry_operand_kind(CUGEO_GEOMETRY_CUDA_WKB,mask);
    return (kind==CUGEO_GEOMETRY_CUDA_ANY ? required : kind)!=CUGEO_GEOMETRY_CUDA_REGION && !(mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT)) &&
        !(g.wkb->summary.axes_mask&~uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY));
}
const uint8_t* operand_byte(Context* c,const uint8_t* values,geometry::OperandRows rows,
    uint64_t row,uint8_t* scratch,cugeo_geometry_cuda_stats* stats) {
    if (!rows.keys) return values+row;
    launched(cugeo_geometry_cuda_cpp_wkb_operand_value(values,rows.keys,rows.count,row,scratch,c->stream,
        &stats->kernel_launches),"operand metadata lookup failed");
    return scratch;
}
void Operands::use(Geometry *&g, const uint8_t *selected, cugeo_geometry_cuda_geometry_kind required) {
    if (!g->wkb)
        return;
    require(used < 2, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "operand owner capacity invariant");
    source_rows[used]=g->rows;
    owned[used] = wkb_operand(context,*g,selected,static_cast<CUstream>(context->stream),stats,{},&row_maps[used],nullptr,nullptr,required);
    g = owned[used++].get();
}
cugeo_geometry_cuda_rt_points Operands::states(const Geometry* g) const {
    if (!g->wkb) return points(g);
    cugeo_geometry_cuda_rt_points view{};
    view.rows=g->rows;
    view.states=g->wkb->view.states;
    view.identity=identity(g->identity);
    view.row_srid=g->row_labels();
    return view;
}
cugeo_geometry_cuda_rt_zones Operands::zone_states(const Geometry *g) const {
    if (!g->wkb)
        return zones(g);
    cugeo_geometry_cuda_rt_zones view{};
    view.rows = g->rows;
    view.states = g->wkb->view.states;
    view.identity = identity(g->identity);
    view.row_srid = g->row_labels();
    return view;
}
cugeo_geometry_cuda_geometry_kind Operands::kind(const Geometry *g) const {
    const auto result = cugeo_geometry_cuda_geometry_operand_kind(g->kind, g->family_mask);
    return result == CUGEO_GEOMETRY_CUDA_ANY ? CUGEO_GEOMETRY_CUDA_POINT : result;
}
void Operands::admit(const Geometry *g, uint64_t count, const uint64_t *selected, uint64_t first) {
    if (!g->wkb || !(g->family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION) || !count)
        return;
    Buffer packet(context, sizeof(cugeo_geometry_cuda_cpp_wkb_failures));
    Drain drain{context};
    auto *device = static_cast<cugeo_geometry_cuda_cpp_wkb_failures *>(packet.address);
    launched(cugeo_geometry_cuda_cpp_wkb_operand_admission(g->wkb->view, selected, first, count, device, context->stream,
                                             &stats->kernel_launches),
             "operand admission failed");
    cugeo_geometry_cuda_cpp_wkb_failures evidence{};
    download(context, &evidence, device, sizeof(evidence));
    drain.retire();
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(evidence));
    ++stats->scalar_reads;
    if (evidence.failed_rows)
        wkb::reject(evidence);
}
bool Operands::planar_xy(const Geometry* g,uint64_t count,const uint64_t* selected,uint64_t first) {
    if (!g->wkb) return g->axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
    if (!(g->axes_mask & ~CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) || !count) return true;
    if (!selected && !first && count==g->rows) return false;
    Buffer packet(context,sizeof(uint32_t));
    Drain drain{context};
    auto* device=static_cast<uint32_t*>(packet.address);
    launched(cugeo_geometry_cuda_cpp_wkb_operand_admission(g->wkb->view,selected,first,count,nullptr,
                 context->stream,&stats->kernel_launches,device),"operand axes admission failed");
    uint32_t other_axes=0;
    download(context,&other_axes,device,sizeof(other_axes));
    drain.retire();
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(other_axes));
    ++stats->scalar_reads;
    stats->scratch_bytes=std::max(stats->scratch_bytes,packet.bytes);
    return !other_axes;
}
uint64_t Operands::window(Geometry *&a, Geometry *&b, uint64_t remaining, uint64_t first,
                          uint64_t other_first, uint64_t other_step, bool *started,
                          cugeo_geometry_cuda_geometry_kind required, const uint64_t *selected, bool pending_work, OperandWorkspace* workspace,
                          cugeo_geometry_cuda_geometry_kind other_kind, uint64_t window_rows) {
    const auto count = std::min(remaining, window_rows ? window_rows : context->options.point_tile);
    auto *c = context;
    auto *s = stats;
    if (pending_work && !a->wkb && (!b || !b->wkb)) {
        synchronize(c);
        pending_work = false;
    }
    Operands previous;
    if (pending_work)
        previous = std::move(*this);
    *this = Operands(c, s);
    try {
        pairs(a, b, count, selected, nullptr, first, 1, other_first, b ? other_step : UINT64_MAX, nullptr,
              static_cast<CUstream>(context->stream), false, false, false, required, other_kind,
              pending_work ? &previous : nullptr,workspace);
    } catch (const Failure &failure) {
        if (started && failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY)
            *started = true;
        throw;
    }
    return count;
}
void Operands::rows(Geometry *&g, uint64_t count, const uint64_t *rows, uint64_t first, uint64_t step,
                    CUstream producer) {
    if (!g->wkb)
        return;
    Geometry *absent = nullptr;
    pairs(g, absent, count, rows, nullptr, first, step, 0, UINT64_MAX, nullptr, producer);
}
void Operands::stage(uint64_t base,uint64_t count) {
    if (!staging || base==cached_base) return;
    uint64_t offset=0;
    if (host_left) {
        staged_left=at<uint64_t>(*staging,offset);
        upload(context,const_cast<uint64_t*>(staged_left),host_left+base,mul(count,8));
        offset=mul(staging_rows,8);
        stats->h2d_bytes=add(stats->h2d_bytes,mul(count,8));
    }
    if (host_right) {
        staged_right=at<uint64_t>(*staging,offset);
        upload(context,const_cast<uint64_t*>(staged_right),host_right+base,mul(count,8));
        offset=add(offset,mul(staging_rows,8));
        stats->h2d_bytes=add(stats->h2d_bytes,mul(count,8));
    }
    if (host_valid) {
        staged_valid=at<uint8_t>(*staging,offset);
        upload(context,const_cast<uint8_t*>(staged_valid),host_valid+base,count);
        stats->h2d_bytes=add(stats->h2d_bytes,count);
    }
    cached_base=base;
}
void Operands::pairs(Geometry *&a, Geometry *&b, uint64_t count, const uint64_t *ar, const uint64_t *br,
                     uint64_t af, uint64_t as, uint64_t bf, uint64_t bs, const uint8_t *valid,
                     CUstream producer, bool host, bool independent, bool pair_diagnostic,
                     cugeo_geometry_cuda_geometry_kind left_kind, cugeo_geometry_cuda_geometry_kind right_kind, Operands *predecessor, OperandWorkspace* workspace) {
    if (!a->wkb && (!b || !b->wkb)) return;
    require(count <= uint64_t(INT64_MAX), CUGEO_GEOMETRY_CUDA_CAPACITY, "operand demand exceeds signed domain");
    auto *c = context;
    // Certified XY Point records cannot fail to decode, so a demand covering
    // the column reads them as a decoded geometry is read: every row, unmasked.
    const auto whole=[&](const Geometry* g,uint64_t n,cugeo_geometry_cuda_geometry_kind kind) {
        return !g || !g->wkb || (certified_points(*g,kind) && n>=g->rows);
    };
    if (!host && !workspace && !predecessor && whole(a,a==b ? mul(count,2) : count,left_kind) &&
        whole(b,count,right_kind)) {
        const auto decode=[&](Geometry*& g,cugeo_geometry_cuda_geometry_kind kind) {
            require(used<2,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"operand owner capacity invariant");
            source_rows[used]=g->rows;
            owned[used]=wkb_operand(c,*g,nullptr,producer,stats,{},&row_maps[used],nullptr,nullptr,kind);
            g=owned[used++].get();
        };
        const bool same=a==b;
        if (a->wkb) decode(a,left_kind);
        if (same) b=a;
        else if (b && b->wkb) decode(b,right_kind);
        return;
    }
    if (workspace) {
        require(!host && left_kind==CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "reusable operand workspace requires a retired Point operand");
        workspace->rows=std::max(workspace->rows,count);
    }
    if (!c->allocation_plan) stats->runtime_baseline = c->residency();
    AllocationPlan allocation(c, stats);
    Event ready;
    stream_owner(c, producer);
    driver(cuEventRecord(ready.value, producer));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
    const bool same = a == b;
    const auto demand_rows=mul(count,same ? 2 : 1);
    auto compact=[&](Geometry* g,uint64_t n,uint64_t& sort,cugeo_geometry_cuda_geometry_kind required) {
        if (!g || !g->wkb || (!workspace && n>=g->rows)) return false;
        launched(cugeo_geometry_cuda_cpp_wkb_operand_sort(nullptr,nullptr,add(n,1),nullptr,&sort,c->stream,nullptr),
                 "operand sort sizing failed");
        if (workspace) return true;
        const auto kind=cugeo_geometry_cuda_geometry_operand_kind(CUGEO_GEOMETRY_CUDA_WKB,g->wkb->summary.families());
        const bool region=(kind==CUGEO_GEOMETRY_CUDA_ANY ? required : kind)==CUGEO_GEOMETRY_CUDA_REGION;
        Layout compact_work;
        compact_work.slot(mul(add(n,1),8));
        compact_work.slot(mul(add(n,1),8));
        compact_work.slot(sort);
        const auto sparse=add(compact_work.bytes,add(operand_work(c,add(n,1),region),
                                                   operand_storage(add(n,1),region,true,g->row_labels()!=nullptr)));
        const auto dense=add(mul(add(g->rows,3)/4,4),add(operand_work(c,g->rows,region),
                                                     operand_storage(g->rows,region,false,g->row_labels()!=nullptr)));
        if (sparse<dense) return true;
        sort=0;
        return false;
    };
    uint64_t sort_bytes=0,other_sort=0;
    const auto left_rows=workspace ? mul(workspace->rows,same ? 2 : 1) : demand_rows;
    const bool ac=compact(a,left_rows,sort_bytes,left_kind);
    const bool bc=!same && compact(b,count,other_sort,right_kind);
    const auto an=ac ? add(left_rows,1) : 0,bn=bc ? add(count,1) : 0;
    sort_bytes=std::max(sort_bytes,other_sort);
    Layout layout;
    const auto am=layout.slot(a->wkb && !ac ? mul(add(a->rows,3)/4,4) : 0);
    const auto bm=layout.slot(b && b->wkb && !same && !bc ? mul(add(b->rows,3)/4,4) : 0);
    const auto ai=layout.slot(mul(an,8)),ao=layout.slot(mul(an,8));
    const auto bi=layout.slot(mul(bn,8)),bo=layout.slot(mul(bn,8));
    const auto temp=layout.slot(sort_bytes),error=layout.slot(8);
    std::optional<Buffer> local_mask;
    auto& mask=workspace ? OperandWorkspace::get(c,workspace->demand,layout.bytes)
                         : local_mask.emplace(c,layout.bytes);
    Drain drain{c};
    auto* ak=ac ? at<uint64_t>(mask,ai) : nullptr;
    auto* bk=same && ac ? ak+count : bc ? at<uint64_t>(mask,bi) : nullptr;
    if (ak) driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(ak),255,mul(an,8),static_cast<CUstream>(c->stream)));
    if (bc) driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(bk),255,mul(bn,8),static_cast<CUstream>(c->stream)));
    auto* left_mask=a->wkb && !ac ? at<uint8_t>(mask,am) : nullptr;
    auto* right_mask=same ? left_mask : b && b->wkb && !bc ? at<uint8_t>(mask,bm) : nullptr;
    if (host && count && (ar || br || valid)) {
        host_left=ar;
        host_right=br;
        host_valid=valid;
        staging_rows=std::min(count,c->options.point_tile);
        const auto bytes=add(mul(staging_rows,8*((ar!=nullptr)+(br!=nullptr))),valid ? staging_rows : 0);
        staging=std::make_unique<Buffer>(c,bytes);
    }
    const auto tile=host ? std::max<uint64_t>(1,std::min(count,c->options.point_tile)) : std::max<uint64_t>(1,count);
    for (uint64_t base=0;;) {
        const auto n=std::min(tile,count-base);
        if (staging) stage(base,n);
        const cugeo_geometry_cuda_cpp_operand_domain left{operand_states(a),a->rows,host ? staged_left : ar,af+base*as,as};
        const cugeo_geometry_cuda_cpp_operand_domain right{b ? operand_states(b) : nullptr,b ? b->rows : 0,
            host ? staged_right : br,bf+base*bs,bs};
        launched(cugeo_geometry_cuda_cpp_wkb_operand_demand(left,right,n,independent,
            host ? staged_valid : valid,left_mask,right_mask,ak,bk,base,base==0,
            at<unsigned long long>(mask,error),c->stream,&stats->kernel_launches),"operand demand failed");
        base+=n;
        if (base==count) break;
    }
    unsigned long long invalid=~0ull;
    download(c,&invalid,at<unsigned long long>(mask,error),8);
    drain.retire();
    if (predecessor)
        *predecessor = Operands{};
    stats->d2h_bytes=add(stats->d2h_bytes,8);
    ++stats->scalar_reads;
    if (pair_diagnostic) pair_row_failure(invalid,"pair","Point","region");
    require(invalid==~0ull,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"operand row map outside geometry");
    drain.retired=false;
    auto materialize=[&](Geometry*& g,const uint8_t* selected,uint64_t n,uint64_t in,uint64_t out,cugeo_geometry_cuda_geometry_kind required) {
        if (!g->wkb) return;
        require(used<2,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"operand owner capacity invariant");
        cugeo_geometry_cuda_cpp_wkb_operand_domain domain{};
        if (n) {
            auto bytes=sort_bytes;
            launched(cugeo_geometry_cuda_cpp_wkb_operand_sort(at<uint64_t>(mask,in),at<uint64_t>(mask,out),n,
                at<uint8_t>(mask,temp),&bytes,c->stream,&stats->primitive_calls),"operand sort failed");
            domain={at<uint64_t>(mask,out),n};
        }
        source_rows[used]=g->rows;
        owned[used]=wkb_operand(c,*g,selected,static_cast<CUstream>(c->stream),stats,domain,&row_maps[used],&mask,staging.get(),required,
                               used==0 ? workspace : nullptr);
        g=owned[used++].get();
    };
    const bool split_neutral=same && a->wkb && !a->wkb->summary.families() && left_kind!=right_kind;
    materialize(a,left_mask,an,ai,ao,left_kind);
    if (split_neutral) materialize(b,left_mask,an,ai,ao,right_kind);
    else if (same) b=a;
    else if (b) materialize(b,right_mask,bn,bi,bo,right_kind);
    drain.settled();
}
std::unique_ptr<Geometry> wkb_operand(Context* c,const Geometry& input,
    const uint8_t* selected,CUstream producer,cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_cpp_wkb_operand_domain domain,geometry::OperandRows* mapping,
    const Buffer* demand,const Buffer* staged,cugeo_geometry_cuda_geometry_kind required,OperandWorkspace* workspace,
    bool region_layout) {
    require(input.storage==Geometry::Storage::Wkb && input.wkb && input.buffer &&
            input.buffer->owner==c,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"operand requires this context's private WKB");
    if (!c->allocation_plan) stats->runtime_baseline=c->residency();
    AllocationPlan allocation(c,stats);
    const auto& view=input.wkb->view;
    auto rows=domain.keys ? domain.rows : view.rows;
    require(rows<CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB operand scan domain exceeded");
    require(view.payload_bytes<(uint64_t{1}<<CUGEO_GEOMETRY_CUDA_CPP_WKB_RING_OFFSET_BITS),
            CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB operand payload exceeds packed ring source domain");
    if (selected) device_span(c,selected,rows);
    stream_owner(c,producer);
    Event ready;
    driver(cuEventRecord(ready.value,producer));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
    const auto mask=input.wkb->summary.families();
    const auto kind = cugeo_geometry_cuda_geometry_operand_kind(CUGEO_GEOMETRY_CUDA_WKB, mask);
    const bool region = region_layout || (kind == CUGEO_GEOMETRY_CUDA_ANY ? required : kind) == CUGEO_GEOMETRY_CUDA_REGION;
    require(!workspace || (!region && !selected && domain.keys),CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "reusable operand conversion requires compact Point rows");
    const bool aggregate=region && selected;
    // Certified XY Point records decode without a scan: no row can fail, and
    // the demanded rows' family and axes facts are those of the whole handle.
    const bool direct=!region_layout && certified_points(input,required);
    uint64_t scan_bytes=0,reduce_bytes=0,select_bytes=0;
    if (selected) launched(cugeo_geometry_cuda_cpp_wkb_operand_select(view,selected,nullptr,nullptr,nullptr,&select_bytes,c->stream,nullptr),"operand selection sizing failed");
    if (region && !aggregate) launched(cugeo_geometry_cuda_cpp_wkb_scan_scratch(add(rows,1),&scan_bytes,c->stream),"operand scan sizing failed");
    if (!direct) launched(cugeo_geometry_cuda_cpp_wkb_failure_scratch(rows,&reduce_bytes,c->stream),"operand reduction sizing failed");
    Layout sl;
    const auto counts_bytes=region ? mul(aggregate ? 1 : add(rows,1),sizeof(cugeo_geometry_cuda_cpp_wkb_counts)) : 0;
    const auto cs=sl.slot(add(counts_bytes,sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata)));
    const auto ms=cs+counts_bytes,rs=sl.slot(direct ? 0 : rows),ts=sl.slot(scan_bytes),ft=sl.slot(reduce_bytes);
    std::optional<Buffer> local_scratch;
    Buffer* scratch=direct ? nullptr : workspace ? &OperandWorkspace::get(c,workspace->conversion,sl.bytes)
                                                 : &local_scratch.emplace(c,sl.bytes);
    auto* counts=region && !aggregate ? at<cugeo_geometry_cuda_cpp_wkb_counts>(*scratch,cs) : nullptr;
    auto* aggregate_total=aggregate ? at<cugeo_geometry_cuda_cpp_wkb_counts>(*scratch,cs) : nullptr;
    auto* metadata=scratch ? at<cugeo_geometry_cuda_cpp_wkb_operand_metadata>(*scratch,ms) : nullptr;
    auto* row_status=scratch ? at<uint8_t>(*scratch,rs) : nullptr;
    struct { cugeo_geometry_cuda_cpp_wkb_counts total;cugeo_geometry_cuda_cpp_wkb_operand_metadata metadata; } evidence{};
    static_assert(sizeof(evidence)==sizeof(cugeo_geometry_cuda_cpp_wkb_counts)+sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata));
    const auto& total=evidence.total;
    const auto reduce=[&] {
        launched(cugeo_geometry_cuda_cpp_wkb_operand_failures(view.payload,view.offsets,row_status,
            {domain.keys,rows},&metadata->failure,
            at<uint8_t>(*scratch,ft),reduce_bytes,c->stream,&stats->primitive_calls),"operand status reduction failed");
    };
    const uint64_t empty[2]={0,0};
    const auto scan=[&] {
        upload(c,&metadata->empty_parts,empty,sizeof(empty));
        launched(cugeo_geometry_cuda_cpp_wkb_status_init(&metadata->facts,c->stream,&stats->kernel_launches),"operand status init failed");
        launched(cugeo_geometry_cuda_cpp_wkb_operand_counts(view,domain,selected,input.identity.srid,region,counts,aggregate_total,metadata,
                     row_status,c->stream,&stats->kernel_launches),"operand scan failed");
        if (region && !aggregate) {
            launched(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts,add(rows,1),at<uint8_t>(*scratch,ts),
                         scan_bytes,c->stream,&stats->primitive_calls),"operand count scan failed");
        }
    };
    if (region || (selected && !direct)) {
        Drain drain{c};
        scan();
        reduce();
        if (region) download(c,&evidence,aggregate ? aggregate_total : counts+rows,sizeof(evidence));
        else download(c,&evidence.metadata,metadata,sizeof(evidence.metadata));
        drain.retire();
        stats->d2h_bytes=add(stats->d2h_bytes,region ? sizeof(evidence) : sizeof(evidence.metadata));
        ++stats->scalar_reads;
        if (evidence.metadata.failure.failed_rows) wkb::reject(evidence.metadata.failure);
    }
    uint64_t count_bytes=0;
    if (direct && selected)
        launched(cugeo_geometry_cuda_cpp_wkb_operand_selected(selected,rows,nullptr,nullptr,&count_bytes,c->stream,nullptr),
            "operand demand count sizing failed");
    std::unique_ptr<Buffer> selected_keys,selection_work,recount;
    Layout select_layout;
    const auto select_count=select_layout.slot(8),select_temp=select_layout.slot(std::max(select_bytes,count_bytes));
    if (direct && selected) {
        selection_work=std::make_unique<Buffer>(c,select_layout.bytes);
        Drain drain{c};
        launched(cugeo_geometry_cuda_cpp_wkb_operand_selected(selected,rows,at<uint64_t>(*selection_work,select_count),
            at<uint8_t>(*selection_work,select_temp),&count_bytes,c->stream,&stats->primitive_calls),
            "operand demand count failed");
        download(c,&evidence.metadata.selected_rows,at<uint64_t>(*selection_work,select_count),8);
        drain.retire();
        stats->d2h_bytes=add(stats->d2h_bytes,8);
        ++stats->scalar_reads;
    }
    Drain selection_drain{c};
    const auto selected_rows=add(evidence.metadata.selected_rows,1);
    // Compact when the demand-sized output with its keys and selection
    // scratch takes fewer bytes than the whole-column output.
    const bool compact_selected=!region_layout && selected && selected_rows<rows &&
        add(operand_storage(selected_rows,region,true,view.row_srid!=nullptr),add(mul(selected_rows,8),
            add(select_layout.bytes,region ? operand_work(c,selected_rows,true,false) : 0)))<
            add(operand_storage(rows,region,false,view.row_srid!=nullptr),region ? operand_work(c,rows,true,false) : 0);
    if (compact_selected) {
        rows=selected_rows;
        selected_keys=std::make_unique<Buffer>(c,mul(rows,8));
        if (!selection_work) selection_work=std::make_unique<Buffer>(c,select_layout.bytes);
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(selected_keys->address),255,mul(rows,8),static_cast<CUstream>(c->stream)));
        launched(cugeo_geometry_cuda_cpp_wkb_operand_select(view,selected,at<uint64_t>(*selected_keys,0),
            at<uint64_t>(*selection_work,select_count),at<uint8_t>(*selection_work,select_temp),
            &select_bytes,c->stream,&stats->primitive_calls),"operand selection failed");
        domain={at<uint64_t>(*selected_keys,0),rows,!region};
    } else selection_work.reset();
    if (aggregate) {
        launched(cugeo_geometry_cuda_cpp_wkb_scan_scratch(add(rows,1),&scan_bytes,c->stream),"operand recount sizing failed");
        Layout rl;
        const auto cb=mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_wkb_counts));
        const auto rc=rl.slot(add(cb,sizeof(cugeo_geometry_cuda_cpp_wkb_operand_metadata))),rm=rc+cb;
        const auto rr=rl.slot(rows),rt=rl.slot(scan_bytes);
        recount=std::make_unique<Buffer>(c,rl.bytes);
        counts=at<cugeo_geometry_cuda_cpp_wkb_counts>(*recount,rc);
        row_status=at<uint8_t>(*recount,rr);
        auto* m=at<cugeo_geometry_cuda_cpp_wkb_operand_metadata>(*recount,rm);
        upload(c,&m->empty_parts,empty,sizeof(empty));
        launched(cugeo_geometry_cuda_cpp_wkb_status_init(&m->facts,c->stream,&stats->kernel_launches),"operand recount init failed");
        launched(cugeo_geometry_cuda_cpp_wkb_operand_counts(view,domain,compact_selected ? nullptr : selected,
            input.identity.srid,true,counts,nullptr,m,
            row_status,c->stream,&stats->kernel_launches),"operand recount failed");
        launched(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts,add(rows,1),at<uint8_t>(*recount,rt),
            scan_bytes,c->stream,&stats->primitive_calls),"operand recount scan failed");
    }
    auto out=std::make_unique<Geometry>();
    out->kind=region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
    const auto fallback=region ? cugeo_geometry_cuda::geometry::null_family(mask&63u,3) : uint8_t{1};
    out->family_mask=1u<<(fallback-1);
    out->allocation_evidence=c->owned_evidence();
    out->rows=rows;
    out->identity=input.identity;
    out->parts=region ? total.parts : 0;
    out->rings=region ? total.rings : 0;
    out->vertices=region ? total.vertices : rows;
    Layout ol;
    const auto co=ol.slot(mul(out->vertices,32)),st=ol.slot(rows),di=ol.slot(rows);
    const auto keys=ol.slot(domain.keys ? mul(rows,8) : 0);
    const auto labels=ol.slot(view.row_srid ? mul(rows,4) : 0);
    const auto fa=region ? ol.slot(rows) : 0;
    const auto* original_families=region ? input.source_family_codes() : nullptr;
    const auto sf=original_families ? ol.slot(rows) : 0;
    const auto rp=region ? ol.slot(mul(add(rows,1),8)) : 0;
    const auto pr=region ? ol.slot(mul(add(total.parts,1),8)) : 0;
    const auto rc=region ? ol.slot(mul(add(total.rings,1),8)) : 0;
    if (workspace) {
        OperandWorkspace::get(c,workspace->output,ol.bytes);
        out->buffer=std::move(workspace->output);
    } else out->buffer=std::make_unique<Buffer>(c,ol.bytes);
    auto& b=*out->buffer;
    Buffer sources(c,region ? mul(total.rings,8) : 0);
    {
        Drain drain{c};
        if (domain.keys) {
            stream_check(c,cugeo_geometry_cuda_rt_runtime_copy(at<uint64_t>(b,keys),domain.keys,mul(rows,8),3,c->stream));
            stats->d2d_bytes=add(stats->d2d_bytes,mul(rows,8));
        }
        const bool scanned=!region && !selected && !direct;
        if (scanned) scan();
        launched(cugeo_geometry_cuda_cpp_wkb_operand_copy(view,domain,region,counts,at<double>(b,co),at<uint8_t>(b,st),
            at<uint8_t>(b,di),region ? at<uint8_t>(b,fa) : nullptr,
            region ? at<uint64_t>(b,rp) : nullptr,region ? at<uint64_t>(b,pr) : nullptr,total.parts,
            region ? at<uint64_t>(b,rc) : nullptr,total.rings,total.vertices,
            at<uint64_t>(sources,0),row_status,
            cugeo_geometry_cuda::geometry::null_family(evidence.metadata.facts.family_mask,fallback),
            original_families,original_families ? at<uint8_t>(b,sf) : nullptr,
            c->stream,&stats->kernel_launches,direct && !compact_selected ? selected : nullptr),"operand copy failed");
        if (view.row_srid && rows) {
            launched(cugeo_geometry_cuda_cpp_srid_gather(view.row_srid,domain.keys,at<uint8_t>(b,st),rows,
                at<int32_t>(b,labels),1,c->stream),"operand label gather failed");
            ++stats->kernel_launches;
        }
        if (scanned) {
            reduce();
            download(c,&evidence.metadata,metadata,sizeof(evidence.metadata));
        }
        drain.retire();
    }
    if (!region && !selected && !direct) {
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(evidence.metadata));
        ++stats->scalar_reads;
        if (evidence.metadata.failure.failed_rows) wkb::reject(evidence.metadata.failure);
    }
    selection_drain.settled();
    const auto& facts=evidence.metadata.facts;
    out->family_mask=facts.family_mask ? facts.family_mask : 1u<<(fallback-1);
    out->axes_mask=facts.axes_mask() ? facts.axes_mask() : uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
    out->present_family_mask=facts.family_mask;
    out->present_axes_mask=facts.family_mask ? facts.present_axes_mask() : 0u;
    out->present_point_axes_mask=facts.family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_POINT ? facts.present_point_axes_mask() : 0u;
    out->empty_parts=evidence.metadata.empty_parts;
    if (region) out->zones={at<double>(b,co),at<uint64_t>(b,rp),at<uint64_t>(b,pr),at<uint64_t>(b,rc),
        at<uint8_t>(b,st),at<uint8_t>(b,fa),at<uint8_t>(b,di),nullptr,nullptr,rows,total.parts,
        total.rings,total.vertices,identity(input.identity)};
    else out->points={at<double>(b,co),at<uint8_t>(b,st),at<uint8_t>(b,di),rows,identity(input.identity)};
    if (original_families) out->zones.source_families=at<uint8_t>(b,sf);
    out->points.row_srid=out->zones.row_srid=view.row_srid ? at<int32_t>(b,labels) : nullptr;
    if (mapping) *mapping={domain.keys ? at<uint64_t>(b,keys) : nullptr,rows};
    stats->observed_peak=c->observed_residency();
    stats->retained_bytes=out->buffer->bytes;
    stats->scratch_bytes=pin_bytes({scratch,&sources,selected_keys.get(),selection_work.get(),recount.get(),demand,staged});
    stats->context_owned_device_bytes=c->owned-reclaimable_bytes({scratch,&sources,selected_keys.get(),selection_work.get(),recount.get(),demand,staged});
    return out;
}
}
