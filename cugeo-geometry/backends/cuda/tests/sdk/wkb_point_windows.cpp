// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "geometry_spans.hpp"
#include "host_allocator.hpp"
#include "wkb_result_fixture.hpp"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <charconv>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace cugeo::geometry::cuda;
void expect(bool ok,const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
uint64_t next_identity() {
    static uint64_t value=0;
    return ++value;
}
struct Record {
    std::string hex,region;
    uint8_t state;
    std::array<bool,3> matches;
};
std::vector<Record> fixture() {
    std::ifstream input(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR)+"/tests/geometry/fixtures/point-windows.tsv");
    std::vector<Record> records;
    for (std::string line;std::getline(input,line);) {
        std::istringstream fields(line);
        unsigned ordinal,state,a,b,c;
        Record row;
        expect(bool(fields>>ordinal>>row.hex>>state>>row.region>>a>>b>>c) && ordinal==records.size(),
               "complete pinned-reference Point window row");
        row.state=uint8_t(state);row.matches={bool(a),bool(b),bool(c)};
        records.push_back(row);
    }
    expect(!records.empty(),"nonempty pinned-reference Point window fixture");
    return records;
}
std::vector<uint8_t> unhex(const std::string& text) {
    std::vector<uint8_t> data;
    for (size_t i=0;i<text.size();i+=2)
        data.push_back(uint8_t(std::stoul(text.substr(i,2),nullptr,16)));
    return data;
}
geometry column(cugeo_geometry_cuda_context* context,CUcontext cuda_context,CUstream stream,
                const std::vector<Record>& records,uint64_t rows,bool region=false,uint64_t leading_nulls=0) {
    std::vector<int64_t> offsets{0};
    std::vector<uint8_t> payload,states(rows),dimensions(rows),families(rows);
    std::vector<std::vector<uint8_t>> patterns;
    std::vector<uint8_t> roots,axes;
    for (const auto& r:records) {
        patterns.push_back(r.hex=="-" ? std::vector<uint8_t>{} : unhex(r.hex));
        const auto tree=r.hex=="-" ? std::optional<wkb_result_fixture::Tree>{}
                                  : wkb_result_fixture::decode(r.hex.c_str());
        roots.push_back(tree ? uint8_t(tree->family) : 0);
        axes.push_back(tree ? uint8_t(tree->axes) : 0);
    }
    uint32_t family_mask=0,axes_mask=0;
    auto source=descriptor<cugeo_geometry_cuda_geometry_desc>();
    source.kind=CUGEO_GEOMETRY_CUDA_WKB;source.rows=rows;source.identity.hi=next_identity();
    const auto null_record=std::find_if(records.begin(),records.end(),[](const auto& r) {return r.state==CUGEO_GEOMETRY_CUDA_NULL;})-records.begin();
    expect(!leading_nulls || null_record<int64_t(records.size()),"leading NULL rows need a NULL record");
    for (uint64_t i=0;i<rows;++i) {
        const auto k=i<leading_nulls ? uint64_t(null_record) : (i-leading_nulls)%records.size();const auto& r=records[k];
        const auto region_data=region ? unhex(r.region) : std::vector<uint8_t>{};
        const auto& data=region ? region_data : patterns[k];
        payload.insert(payload.end(),data.begin(),data.end());offsets.push_back(payload.size());
        states[i]=region ? CUGEO_GEOMETRY_CUDA_NONEMPTY : r.state;
        dimensions[i]=region ? 0 : axes[k];
        axes_mask|=1u<<dimensions[i];
        families[i]=region ? 3 : roots[k];
        if (families[i]) family_mask|=1u<<(families[i]-1);
        source.parts+=states[i]!=CUGEO_GEOMETRY_CUDA_NULL;
        if (region) {
            const auto tree=*wkb_result_fixture::decode(r.region.c_str());
            source.rings+=tree.rings.size();
            for (const auto& ring:tree.rings) source.vertices+=ring.size();
        } else source.vertices+=r.state==CUGEO_GEOMETRY_CUDA_NONEMPTY;
    }
    source.states=states.data();source.states_bytes=states.size();
    source.dimensions=dimensions.data();source.dimensions_bytes=dimensions.size();
    source.families=families.data();source.families_bytes=families.size();
    source.wkb_offsets=offsets.data();source.wkb_offsets_bytes=offsets.size()*8;
    source.wkb_payload=payload.data();source.wkb_payload_bytes=payload.size();
    auto shape=cugeo::geometry::cuda::sdk_test::fill_shape(source,
        {family_mask,axes_mask},
        cuda_context,stream,0);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_geometry* out=nullptr;
    check(cugeo_geometry_cuda_geometry_fill_device(context,&shape,cugeo::geometry::cuda::sdk_test::fill_from_spans,&source,&out,nullptr,&d),d);
    return geometry(out);
}
void empty_domain(cugeo_geometry_cuda_context* context,CUcontext cuda_context,CUstream stream,
                  const std::vector<Record>& records,uint64_t tile) {
    auto tree=*wkb_result_fixture::decode(records.front().hex.c_str());
    tree.rings.front().front()[0]=UINT64_C(0x7ff0000000000000);
    Record input{wkb_result_fixture::encode(tree,true,false,false),records.front().region,
                 CUGEO_GEOMETRY_CUDA_NONEMPTY,{}};
    auto points=column(context,cuda_context,stream,{input},1);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    auto request=descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;

    const uint64_t zero=0;
    auto shape=descriptor<cugeo_geometry_cuda_geometry_desc>();
    shape.kind=CUGEO_GEOMETRY_CUDA_REGION;shape.coordinate_stride_bytes=32;shape.identity.hi=next_identity();
    shape.row_parts=shape.part_rings=shape.ring_coordinates=&zero;
    shape.row_parts_bytes=shape.part_rings_bytes=shape.ring_coordinates_bytes=8;
    cugeo_geometry_cuda_geometry* raw=nullptr;
    check(cugeo_geometry_cuda_geometry_upload(context,&shape,&raw,&d),d);geometry regions(raw);
    auto keys=descriptor<cugeo_geometry_cuda_group_keys>();keys.version_hi=29;
    cugeo_geometry_cuda_index* empty=nullptr;check(cugeo_geometry_cuda_index_prepare(context,raw,&keys,&empty,nullptr,&d),d);
    cugeo::geometry::cuda::index index(empty);auto info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(empty,&info,&d),d);
    request.left_count=1;request.expected_region_identity=info.region_identity;
    request.expected_key_version_hi=keys.version_hi;
    cugeo_geometry_cuda_result* output=nullptr;
    check(cugeo_geometry_cuda_execute_prepared(context,points.get(),empty,&request,&output,nullptr,&d),d);
    result owner(output);auto extent=descriptor<cugeo_geometry_cuda_result_info>();
    check(cugeo_geometry_cuda_result_get_info(output,&extent,&d),d);
    expect(extent.kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS && extent.length==0,
           "an empty Region domain reads no Point coordinates and returns no groups");
    const auto null_record=std::find_if(records.begin(),records.end(),[](const auto& r) {return r.state==CUGEO_GEOMETRY_CUDA_NULL;});
    expect(null_record!=records.end(),"reference contains a NULL Point");
    auto nulls=column(context,cuda_context,stream,{*null_record},9);
    auto scalar=descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    scalar.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;scalar.point_count=9;
    uint64_t count=UINT64_MAX;
    check(cugeo_geometry_cuda_count_scalar_region_points(context,nulls.get(),nulls.get(),&scalar,&count,nullptr,&d),d);
    expect(count==0,"identical neutral operands preserve strict NULL across windows");
    scalar.point_count=1;
    check(cugeo_geometry_cuda_count_scalar_region_points(context,points.get(),nulls.get(),&scalar,&count,nullptr,&d),d);
    expect(count==0,"a NULL scalar Region reads no unused Point coordinates");
    auto delayed=column(context,cuda_context,stream,{*null_record,records.front()},2);
    auto scalar_regions=column(context,cuda_context,stream,records,1,true);
    scalar.point_count=2;
    check(cugeo_geometry_cuda_count_scalar_region_points(context,delayed.get(),scalar_regions.get(),&scalar,&count,nullptr,&d),d);
    expect(count==uint64_t(records.front().matches[0]),
           "a leading NULL window does not suppress later Region demand");
    const auto native_rows=tile+1;
    std::vector<double> coordinates(native_rows*4);
    std::vector<uint8_t> states(native_rows,CUGEO_GEOMETRY_CUDA_NULL),dimensions(native_rows,CUGEO_GEOMETRY_CUDA_XY);
    states.back()=CUGEO_GEOMETRY_CUDA_NONEMPTY;
    const auto point=*wkb_result_fixture::decode(records.front().hex.c_str());
    std::memcpy(coordinates.data()+tile*4,point.rings.front().front().data(),2*sizeof(double));
    auto native=descriptor<cugeo_geometry_cuda_geometry_desc>();
    native.kind=CUGEO_GEOMETRY_CUDA_POINT;native.rows=native.vertices=native_rows;
    native.coordinate_stride_bytes=32;native.coordinates=coordinates.data();
    native.coordinates_bytes=coordinates.size()*sizeof(double);
    native.states=states.data();native.states_bytes=states.size();
    native.dimensions=dimensions.data();native.dimensions_bytes=dimensions.size();
    native.identity.hi=next_identity();
    cugeo_geometry_cuda_geometry* raw_native=nullptr;
    check(cugeo_geometry_cuda_geometry_upload(context,&native,&raw_native,&d),d);geometry native_points(raw_native);
    scalar.point_count=native_rows;
    check(cugeo_geometry_cuda_count_scalar_region_points(context,native_points.get(),scalar_regions.get(),&scalar,&count,nullptr,&d),d);
    expect(count==uint64_t(records.front().matches[0]),
           "native Points demand the scalar WKB Region beyond the configured tile");
}
void selected_axes(cugeo_geometry_cuda_context* context,CUcontext cuda_context,CUstream stream,
                   const std::vector<Record>& records,cugeo_geometry_cuda_index* index,
                   const cugeo_geometry_cuda_index_info& info,uint64_t key_version,uint64_t regions) {
    auto tree=*wkb_result_fixture::decode(records.front().hex.c_str());
    tree.axes=1;tree.rings.front().front().push_back(UINT64_C(0x3ff0000000000000));
    Record xyz{wkb_result_fixture::encode(tree,true,false,false),records.front().region,
               CUGEO_GEOMETRY_CUDA_NONEMPTY,{}};
    auto points=column(context,cuda_context,stream,{xyz,records[0],records[1]},3);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>();auto point_info=descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(context,points.get(),&point_info,&d),d);
    auto accumulator=descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    accumulator.kind=CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    accumulator.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto request=descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    request.cuda_context=cuda_context;request.producer_stream=stream;
    request.expected_point_identity=point_info.identity;
    request.accumulators=&accumulator;request.accumulator_count=1;
    request.accumulators_bytes=sizeof(accumulator);
    request.spatial=descriptor<cugeo_geometry_cuda_prepared_request>();
    auto& spatial=request.spatial;
    spatial.operation=CUGEO_GEOMETRY_CUDA_DWITHIN;spatial.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    spatial.left_offset=1;spatial.left_count=2;spatial.expected_region_identity=info.region_identity;
    spatial.expected_key_version_hi=key_version;
    spatial.radius=descriptor<cugeo_geometry_cuda_radius_desc>();spatial.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    spatial.radius.count=1;spatial.radius.scalar_validity=1;
    cugeo_geometry_cuda_result* raw=nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(context,points.get(),index,&request,&raw,
                                                     nullptr,nullptr,&d),d);
    result output(raw);std::vector<uint64_t> ids(regions),counts(regions);
    std::vector<int64_t> values(regions);std::vector<uint8_t> valid(regions);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(raw,ids.data(),values.data(),counts.data(),
                                                         valid.data(),1,regions,&d),d);
    const auto expected=uint64_t(records[0].matches[2])+records[1].matches[2];
    for (uint64_t i=0;i<regions;++i)
        expect(ids[i]==i && counts[i]==expected && values[i]==int64_t(expected) && valid[i],
               "undemanded XYZ rows do not decline the reference-backed XY reduction");
    spatial.left_offset=0;spatial.left_count=1;raw=nullptr;
    const auto status=cugeo_geometry_cuda_reduce_prepared_point_regions_device(context,points.get(),index,&request,&raw,
                                                                nullptr,nullptr,&d);
    result rejected(raw);
    expect(status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw,"a demanded XYZ Point retains the planar capability refusal");
}
void classifications(cugeo_geometry_cuda_result* raw,CUstream stream,const std::vector<Record>& records,
                     uint64_t first,uint64_t rows,uint64_t region_count,size_t operation) {
    result output(raw);auto view=descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo::geometry::cuda::test_support::OwnedLease lease;
    check(cugeo_geometry_cuda_result_borrow_point_region_classifications_device(output.get(),stream,&view,lease.out(),&d),d);
    expect(view.first_point==first && view.point_count==rows-first && view.region_count==region_count,
           "classification lease retains the declared source domain");
    std::vector<uint32_t> counts(rows-first);std::vector<uint64_t> firsts(rows-first),multi(view.multi_point_count),offsets(view.multi_point_count+1),hits(view.multi_match_count);
    const auto copy=[&](auto* dst,const auto* src,uint64_t n) {
        if (n) expect(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(dst),reinterpret_cast<CUdeviceptr>(src),n*sizeof(*dst),stream)==CUDA_SUCCESS,"classification payload copy");
    };
    copy(counts.data(),view.match_counts,counts.size());copy(firsts.data(),view.first_regions,firsts.size());
    copy(multi.data(),view.multi_points,multi.size());copy(offsets.data(),view.multi_offsets,view.multi_point_count ? offsets.size() : 0);
    copy(hits.data(),view.multi_regions,hits.size());
    expect(cuStreamSynchronize(stream)==CUDA_SUCCESS,"classification payload retirement");
    check(lease.release(&d),d);
    uint64_t m=0;
    for (uint64_t i=0;i<rows-first;++i) {
        const bool hit=records[(first+i)%records.size()].matches[operation];
        expect(counts[i]==(hit ? region_count : 0) && (hit ? firsts[i]<region_count : firsts[i]==UINT64_MAX),"classification counts and source ordinals against pinned PostGIS");
        if (hit) {
            expect(m<multi.size() && multi[m]==i && offsets[m]==region_count*m && offsets[m+1]==region_count*(m+1),"complete multi-match source rows and offsets");
            std::vector<uint64_t> bag(hits.begin()+region_count*m,hits.begin()+region_count*(m+1));std::sort(bag.begin(),bag.end());
            std::vector<uint64_t> expected(region_count);for (uint64_t k=0;k<region_count;++k) expected[k]=k;
            expect(bag==expected,"duplicate physical region occurrences survive windows");++m;
        }
    }
    expect(m==multi.size(),"no extra multi-match rows");
}
void run(uint64_t rows,bool bounded,uint64_t tile,uint64_t region_count,uint64_t work,
         std::optional<size_t> only_operation) {
    expect(rows>0 && tile>0 && region_count>0 && work>0,"positive Point window extent");
    expect(cudaSetDevice(0)==cudaSuccess && cudaFree(nullptr)==cudaSuccess,"initialize device");
    CUcontext cuda_context=nullptr;CUstream stream=nullptr;
    expect(cuCtxGetCurrent(&cuda_context)==CUDA_SUCCESS &&
           cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS,"producer stream");
    std::unique_ptr<CUstream_st,decltype(&cuStreamDestroy)> stream_owner(stream,cuStreamDestroy);
    cugeo::geometry::cuda::test::HostAllocator allocator;auto callbacks=allocator.callbacks();
    uint64_t device_limit=UINT64_MAX;
    auto options=cugeo::geometry::cuda::test_support::options();
    options.owned_device_limit=[](void* state,uint64_t) {return *static_cast<uint64_t*>(state);};
    options.owned_device_limit_state=&device_limit;
    options.owned_device_bytes=uint64_t{8}<<30;options.point_tile=tile;options.output_rows=rows*region_count;
    options.host_output_bytes=uint64_t{1}<<30;options.work_per_launch=work;options.device_allocator=&callbacks;
    {
    auto owner=create_context(options);auto records=fixture();
    auto points=column(owner.get(),cuda_context,stream,records,rows);
    auto regions=column(owner.get(),cuda_context,stream,records,region_count,true);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>();auto keys=descriptor<cugeo_geometry_cuda_group_keys>();
    const std::vector<int64_t> values(region_count,7);const std::vector<uint8_t> valid(region_count,1);
    keys.values=values.data();keys.validity=valid.data();keys.rows=region_count;keys.version_hi=11;
    cugeo_geometry_cuda_index* raw_index=nullptr;
    check(cugeo_geometry_cuda_index_prepare(owner.get(),regions.get(),&keys,&raw_index,nullptr,&d),d);
    cugeo::geometry::cuda::index index(raw_index);auto info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(raw_index,&info,&d),d);
    if (!only_operation || *only_operation==0) {
        empty_domain(owner.get(),cuda_context,stream,records,tile);
        selected_axes(owner.get(),cuda_context,stream,records,raw_index,info,keys.version_hi,region_count);
        check(cugeo_geometry_cuda_index_get_info(raw_index,&info,&d),d);
    }
    auto request=descriptor<cugeo_geometry_cuda_prepared_request>();
    request.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;request.expected_region_identity=info.region_identity;
    request.expected_key_version_hi=keys.version_hi;
    auto point_info=descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(owner.get(),points.get(),&point_info,&d),d);
    const auto baseline=allocator.live.load();
    const auto measure=[&](const char* mode,auto call) {
        expect(cudaDeviceSynchronize()==cudaSuccess,"retire preceding pool releases before measuring");
        allocator.peak=allocator.live.load();
        const auto start=allocator.live.load();
        cuuint64_t reset=0;
        expect(cuMemPoolSetAttribute(allocator.pool(),CU_MEMPOOL_ATTR_USED_MEM_HIGH,&reset)==CUDA_SUCCESS,
               "reset active device-pool high water");
        // Fixed workspace budget excludes retained inputs/index and forces
        // traversal to advance without a full normalized Point copy.
        device_limit=bounded ? start+(uint64_t{1}<<20) : UINT64_MAX;
        allocator.budget=device_limit;
        cugeo_geometry_cuda_result* output=nullptr;auto stats=descriptor<cugeo_geometry_cuda_stats>();
        const auto status=call(&output,&stats);
        allocator.budget=UINT64_MAX;
        device_limit=UINT64_MAX;
        cuuint64_t pool_peak=0;
        expect(cuMemPoolGetAttribute(allocator.pool(),CU_MEMPOOL_ATTR_USED_MEM_HIGH,&pool_peak)==CUDA_SUCCESS,
               "read active device-pool high water");
        std::cout<<"count-memory mode="<<mode<<" rows="<<rows<<" tile="<<tile
                 <<" operation="<<request.operation<<" first="<<request.left_offset<<" baseline="<<start<<" peak="<<allocator.peak.load()
                 <<" added="<<allocator.peak.load()-start<<" pool-used-high="<<pool_peak<<" reads="<<stats.scalar_reads<<" status="<<status<<'\n';
        check(status,d);return result(output);
    };
    for (size_t operation=0;operation<3;++operation) {
        if (only_operation && operation!=*only_operation) continue;
        request.operation=operation==0 ? CUGEO_GEOMETRY_CUDA_INTERSECTS : operation==1 ? CUGEO_GEOMETRY_CUDA_TOUCHES : CUGEO_GEOMETRY_CUDA_DWITHIN;
        request.radius={};
        if (operation==2) {
            request.radius=descriptor<cugeo_geometry_cuda_radius_desc>();request.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
            request.radius.count=1;request.radius.scalar_validity=1;
        }
        // A shifted domain exercises global payload addressing as well as
        // the accelerated complete-domain Intersects count.
        for (uint64_t first:{uint64_t{0},std::min<uint64_t>(7,rows-1)}) {
            request.left_offset=first;request.left_count=rows-first;
            uint64_t matched=0;
            for (uint64_t i=first;i<rows;++i) matched+=records[i%records.size()].matches[operation];
            auto scalar=descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
            scalar.operation=request.operation;scalar.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
            scalar.first_point=first;scalar.point_count=rows-first;
            scalar.region_row=std::min<uint64_t>(3,region_count-1);
            if (operation==2) scalar.flags=CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS;
            uint64_t scalar_count=UINT64_MAX;
            measure("scalar-count",[&](auto,auto stats) {
                return cugeo_geometry_cuda_count_scalar_region_points(owner.get(),points.get(),regions.get(),
                    &scalar,&scalar_count,stats,&d);
            });
            expect(scalar_count==matched,"scalar count against pinned PostGIS");
            {
                auto output=measure("scalar-mask",[&](auto out,auto stats) {
                    return cugeo_geometry_cuda_evaluate_scalar_region_points(owner.get(),points.get(),regions.get(),
                        &scalar,out,stats,&d);
                });
                std::vector<uint8_t> values(rows-first),validity(rows-first);
                check(cugeo_geometry_cuda_result_copy_booleans_host(output.get(),values.data(),validity.data(),rows-first,&d),d);
                for (uint64_t i=0;i<rows-first;++i) {
                    const auto& record=records[(first+i)%records.size()];
                    expect(bool(validity[i])==(record.state!=CUGEO_GEOMETRY_CUDA_NULL) &&
                           (!validity[i] || bool(values[i])==record.matches[operation]),
                           "scalar window mask against pinned PostGIS");
                }
            }
            if (operation!=2) {
                auto output=measure(operation==0 ? "intersects" : "touches",[&](auto out,auto stats) {
                    return cugeo_geometry_cuda_execute_prepared(owner.get(),points.get(),raw_index,&request,out,stats,&d);
                });
                int64_t key=-1,count=-1;uint8_t key_valid=0;
                check(cugeo_geometry_cuda_result_copy_counts_host(output.get(),&key,&key_valid,&count,1,&d),d);
                auto info=descriptor<cugeo_geometry_cuda_result_info>();
                check(cugeo_geometry_cuda_result_get_info(output.get(),&info,&d),d);
                expect(info.length==(matched ? 1 : 0),"nonzero groups against pinned PostGIS");
                if (matched)
                    expect(key==7 && key_valid && count==int64_t(region_count*matched),"full grouped result against pinned PostGIS multiplicities");
                // Selections flag Points by their row in the left domain, so
                // every window after the first lands at its own offset.
                for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
                    auto selection=request;selection.consumer=consumer;cugeo_geometry_cuda_result* raw=nullptr;
                    check(cugeo_geometry_cuda_execute_prepared(owner.get(),points.get(),raw_index,&selection,&raw,nullptr,&d),d);
                    result output(raw);auto info=descriptor<cugeo_geometry_cuda_result_info>();
                    check(cugeo_geometry_cuda_result_get_info(raw,&info,&d),d);
                    std::vector<uint64_t> actual(info.length),expected;
                    check(cugeo_geometry_cuda_result_copy_selection_host(raw,actual.data(),actual.size(),&d),d);
                    for (uint64_t i=first;i<rows;++i)
                        if (records[i%records.size()].matches[operation]==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS)) expected.push_back(i);
                    expect(actual==expected,"windowed selection rows against pinned PostGIS");
                }
            }
            auto accumulator=descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
            accumulator.kind=CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
            accumulator.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
            auto reduce=descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
            reduce.cuda_context=cuda_context;reduce.producer_stream=stream;reduce.device_ordinal=0;
            reduce.spatial=request;reduce.expected_point_identity=point_info.identity;
            reduce.accumulators=&accumulator;reduce.accumulator_count=1;reduce.accumulators_bytes=sizeof(accumulator);
            auto telemetry=descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
            const auto reduction_rows=[&](const result& output) {
                std::vector<uint64_t> ids(region_count),counts(region_count);std::vector<int64_t> sums(region_count);std::vector<uint8_t> validity(region_count);
                check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(output.get(),ids.data(),sums.data(),counts.data(),validity.data(),1,region_count,&d),d);
                for (unsigned i=0;i<region_count;++i)
                    expect(ids[i]==i && counts[i]==matched && sums[i]==int64_t(matched) && validity[i],
                           "complete region reduction rows against pinned PostGIS");
            };
            {
                auto output=measure(operation==2 ? "dwithin-reduce" : "topology-reduce",[&](auto out,auto stats) {
                    return cugeo_geometry_cuda_reduce_prepared_point_regions_device(owner.get(),points.get(),raw_index,&reduce,out,&telemetry,stats,&d);
                });
                // contracts/prepared-point-region-reduction.md: one pass per WKB
                // window; a window holds the whole domain when it fits half the
                // room, and never fewer than point_tile rows. The 1 MiB budget
                // holds less than the domain's windows.
                expect(bounded ? telemetry.point_tiles>1 && telemetry.point_tiles<=(rows-first-1)/tile+1
                               : telemetry.point_tiles==1,
                       "reduction reports every WKB window pass");
                reduction_rows(output);
            }
            if (bounded && operation==0) {
                // contracts/prepared-point-region-reduction.md: a first window
                // that cannot be allocated is halved and loaded again. Decoded
                // coordinates take 32 bytes per Point, so the whole domain's
                // window is refused and its halves are not.
                allocator.refuse_from=(rows-first)*32;
                cugeo_geometry_cuda_result* raw=nullptr;
                const auto status=cugeo_geometry_cuda_reduce_prepared_point_regions_device(owner.get(),points.get(),raw_index,&reduce,&raw,&telemetry,nullptr,&d);
                allocator.refuse_from=UINT64_MAX;
                result output(raw);
                check(status,d);
                expect(telemetry.point_tiles>1,"a refused whole-domain window is halved");
                reduction_rows(output);
            }
            if (operation==2) continue;
            auto classify=descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
            classify.spatial=request;classify.expected_point_identity=point_info.identity;
            // Classification necessarily retains per-Point outputs and extras.
            expect(cudaDeviceSynchronize()==cudaSuccess,"retire preceding pool releases before classification measurement");
            allocator.peak=allocator.live.load();cugeo_geometry_cuda_result* raw=nullptr;auto classification_stats=descriptor<cugeo_geometry_cuda_stats>();
            const auto classification_start=allocator.live.load();
            cuuint64_t reset=0;
            expect(cuMemPoolSetAttribute(allocator.pool(),CU_MEMPOOL_ATTR_USED_MEM_HIGH,&reset)==CUDA_SUCCESS,
                   "reset classification active device-pool high water");
            // Mandatory classifications and multi-match output fit; whole
            // extras do not, exercising selected rereads under the same cap.
            allocator.refuse_from=bounded ? (rows-first)*24+8192 : UINT64_MAX;
            check(cugeo_geometry_cuda_classify_prepared_point_regions_device(owner.get(),points.get(),raw_index,&classify,&raw,&telemetry,&classification_stats,&d),d);
            allocator.refuse_from=UINT64_MAX;
            cuuint64_t pool_peak=0;
            expect(cuMemPoolGetAttribute(allocator.pool(),CU_MEMPOOL_ATTR_USED_MEM_HIGH,&pool_peak)==CUDA_SUCCESS,
                   "read classification active device-pool high water");
            std::cout<<"count-memory mode=classify rows="<<rows<<" tile="<<tile
                     <<" operation="<<request.operation<<" first="<<request.left_offset<<" baseline="<<classification_start<<" peak="<<allocator.peak.load()
                     <<" added="<<allocator.peak.load()-classification_start
                     <<" pool-used-high="<<pool_peak<<" reads="<<classification_stats.scalar_reads<<" passes="<<telemetry.point_tiles<<'\n';
            classifications(raw,stream,records,first,rows,region_count,operation);
        }
    }
    auto final_info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(raw_index,&final_info,&d),d);
    expect(final_info.retained_device_bytes>=info.retained_device_bytes &&
           allocator.live==baseline+final_info.retained_device_bytes-info.retained_device_bytes,
           "all temporary windows and outputs released; only index accelerators remain");
    }
    expect(allocator.live==0 && allocator.outstanding()==0,"allocator final lifetime");
    expect(cuStreamDestroy(stream_owner.release())==CUDA_SUCCESS,"producer stream release");
}
}
void paged_order(uint64_t tile,uint64_t windows) {
    const auto rows=tile*windows;constexpr uint64_t region_count=2;
    expect(cudaSetDevice(0)==cudaSuccess && cudaFree(nullptr)==cudaSuccess,"initialize device");
    CUcontext cuda_context=nullptr;CUstream stream=nullptr;
    expect(cuCtxGetCurrent(&cuda_context)==CUDA_SUCCESS &&
           cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS,"producer stream");
    std::unique_ptr<CUstream_st,decltype(&cuStreamDestroy)> stream_owner(stream,cuStreamDestroy);
    cugeo::geometry::cuda::test::HostAllocator allocator;auto callbacks=allocator.callbacks();
    uint64_t device_limit=UINT64_MAX;
    auto options=cugeo::geometry::cuda::test_support::options();
    options.owned_device_limit=[](void* state,uint64_t) {return *static_cast<uint64_t*>(state);};
    options.owned_device_limit_state=&device_limit;
    options.owned_device_bytes=uint64_t{8}<<30;options.point_tile=tile;options.output_rows=rows*region_count;
    options.host_output_bytes=uint64_t{1}<<30;options.device_allocator=&callbacks;
    {
    auto owner=create_context(options);auto records=fixture();
    auto points=column(owner.get(),cuda_context,stream,records,rows);
    auto regions=column(owner.get(),cuda_context,stream,records,region_count,true);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>();auto keys=descriptor<cugeo_geometry_cuda_group_keys>();
    const std::vector<int64_t> values(region_count,7);const std::vector<uint8_t> valid(region_count,1);
    keys.values=values.data();keys.validity=valid.data();keys.rows=region_count;keys.version_hi=13;
    cugeo_geometry_cuda_index* raw_index=nullptr;
    check(cugeo_geometry_cuda_index_prepare(owner.get(),regions.get(),&keys,&raw_index,nullptr,&d),d);
    cugeo::geometry::cuda::index index(raw_index);auto info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(raw_index,&info,&d),d);
    auto point_info=descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(owner.get(),points.get(),&point_info,&d),d);
    auto request=descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.left_count=rows;request.expected_region_identity=info.region_identity;
    request.expected_key_version_hi=keys.version_hi;
    uint64_t matched=0;
    for (uint64_t i=0;i<rows;++i) matched+=records[i%records.size()].matches[0];
    // `call` under `budget` bytes above the current residency (UINT64_MAX:
    // none); returns its status and the bytes it added at its peak.
    const auto budgeted=[&](uint64_t budget,auto call) {
        expect(cudaDeviceSynchronize()==cudaSuccess,"retire preceding pool releases");
        const auto start=allocator.live.load();allocator.peak=start;
        device_limit=budget==UINT64_MAX ? UINT64_MAX : start+budget;allocator.budget=device_limit;
        const auto status=call();
        allocator.budget=UINT64_MAX;device_limit=UINT64_MAX;
        expect(status==CUGEO_GEOMETRY_CUDA_SUCCESS || (budget!=UINT64_MAX && status==CUGEO_GEOMETRY_CUDA_CAPACITY),
               "a budgeted run succeeds or reports capacity");
        return std::pair<cugeo_geometry_cuda_status,uint64_t>{status,allocator.peak.load()-start};
    };
    auto accumulator=descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    accumulator.kind=CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    accumulator.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    auto reduce=descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
    reduce.cuda_context=cuda_context;reduce.producer_stream=stream;reduce.device_ordinal=0;
    reduce.spatial=request;reduce.spatial.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    reduce.expected_point_identity=point_info.identity;
    reduce.accumulators=&accumulator;reduce.accumulator_count=1;reduce.accumulators_bytes=sizeof(accumulator);
    uint64_t paged=0;
    const auto reduction=[&](uint64_t budget) {
        auto telemetry=descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();cugeo_geometry_cuda_result* raw=nullptr;
        const auto [status,added]=budgeted(budget,[&] {
            return cugeo_geometry_cuda_reduce_prepared_point_regions_device(owner.get(),points.get(),raw_index,&reduce,&raw,&telemetry,nullptr,&d);
        });
        result output(raw);
        if (status) return std::pair{status,added};
        // contracts/prepared-point-region-reduction.md: one pass per WKB window;
        // the whole domain fits the unbudgeted room, and a window is never
        // fewer than point_tile rows.
        expect(budget==UINT64_MAX ? telemetry.point_tiles==1
                                  : telemetry.point_tiles>=1 && telemetry.point_tiles<=windows,
               "one reduction pass per WKB window");
        paged+=telemetry.point_tiles>1 && telemetry.point_order_pages>telemetry.point_tiles;
        std::vector<uint64_t> ids(region_count),counts(region_count);std::vector<int64_t> sums(region_count);std::vector<uint8_t> validity(region_count);
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(raw,ids.data(),sums.data(),counts.data(),validity.data(),1,region_count,&d),d);
        for (unsigned i=0;i<region_count;++i)
            expect(ids[i]==i && counts[i]==matched && sums[i]==int64_t(matched) && validity[i],
                   "budgeted reduction rows against pinned PostGIS");
        return std::pair{status,added};
    };
    const auto selection=[&](uint32_t consumer,uint64_t budget) {
        auto selection=request;selection.consumer=consumer;cugeo_geometry_cuda_result* raw=nullptr;
        const auto [status,added]=budgeted(budget,[&] {
            return cugeo_geometry_cuda_execute_prepared(owner.get(),points.get(),raw_index,&selection,&raw,nullptr,&d);
        });
        result output(raw);
        if (status) return std::pair{status,added};
        auto info=descriptor<cugeo_geometry_cuda_result_info>();
        check(cugeo_geometry_cuda_result_get_info(raw,&info,&d),d);
        std::vector<uint64_t> actual(info.length),expected;
        check(cugeo_geometry_cuda_result_copy_selection_host(raw,actual.data(),actual.size(),&d),d);
        for (uint64_t i=0;i<rows;++i)
            if (records[i%records.size()].matches[0]==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS)) expected.push_back(i);
        expect(actual==expected,"budgeted selection rows against pinned PostGIS");
        return std::pair{status,added};
    };
    // The whole sort storage of a point_tile window is 16 bytes per Point; a
    // paged order holds half of that in its layout plus one page. `call` runs
    // from its unbudgeted need down in steps of that storage to the last
    // budget it completes, then from one such step below it to two above in
    // steps of an 8th: the band where the windows are at point_tile rows and
    // their orders fit whole, page or decline.
    const auto sort_bytes=16*tile,step=sort_bytes/8;
    const auto sweep=[&](auto call) {
        auto budget=call(UINT64_MAX).second;
        while (budget>sort_bytes && call(budget-sort_bytes).first==CUGEO_GEOMETRY_CUDA_SUCCESS) budget-=sort_bytes;
        for (auto b=budget-std::min(budget,sort_bytes)+step;b<budget+2*sort_bytes;b+=step) call(b);
    };
    sweep(reduction);
    for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS})
        sweep([&](uint64_t budget) {return selection(consumer,budget);});
    std::cout<<"paged-order windows="<<windows<<" tile="<<tile<<" paged reductions="<<paged<<'\n';
    expect(paged>0,"some budget orders every WKB window in row pages");
    }
    expect(allocator.live==0 && allocator.outstanding()==0,"allocator final lifetime");
    expect(cuStreamDestroy(stream_owner.release())==CUDA_SUCCESS,"producer stream release");
}
// Admission must reserve requested outputs before sizing WKB windows so the
// peak includes both (contracts/prepared-point-region-reduction.md).
void late_demand(uint64_t tile,uint64_t rows) {
    constexpr uint64_t region_count=5,floor=uint64_t(2)<<20;
    expect(cudaSetDevice(0)==cudaSuccess && cudaFree(nullptr)==cudaSuccess,"initialize device");
    CUcontext cuda_context=nullptr;CUstream stream=nullptr;
    expect(cuCtxGetCurrent(&cuda_context)==CUDA_SUCCESS &&
           cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS,"producer stream");
    std::unique_ptr<CUstream_st,decltype(&cuStreamDestroy)> stream_owner(stream,cuStreamDestroy);
    cugeo::geometry::cuda::test::HostAllocator allocator;auto callbacks=allocator.callbacks();
    uint64_t device_limit=UINT64_MAX;
    auto options=cugeo::geometry::cuda::test_support::options();
    options.owned_device_limit=[](void* state,uint64_t) {return *static_cast<uint64_t*>(state);};
    options.owned_device_limit_state=&device_limit;
    options.owned_device_bytes=uint64_t{8}<<30;options.point_tile=tile;options.output_rows=rows*region_count;
    options.host_output_bytes=uint64_t{1}<<30;options.device_allocator=&callbacks;
    {
    auto owner=create_context(options);auto records=fixture();
    auto points=column(owner.get(),cuda_context,stream,records,rows);
    auto regions=column(owner.get(),cuda_context,stream,records,region_count,true);
    // The pinned square with collinear vertices along its edges: the same
    // point set, so the same pinned answers, and a Region whose decode takes
    // most of the budget.
    auto dense_record=records.front();uint64_t vertices=0;
    {
        auto tree=*wkb_result_fixture::decode(dense_record.region.c_str());
        auto& ring=tree.rings.front();wkb_result_fixture::Line dense;
        constexpr uint64_t per_edge=uint64_t(1)<<16;
        for (size_t e=0;e+1<ring.size();++e) {
            double a[2],b[2];std::memcpy(a,ring[e].data(),16);std::memcpy(b,ring[e+1].data(),16);
            expect(a[0]==b[0] || a[1]==b[1],"the pinned Region is an axis-aligned rectangle");
            for (uint64_t j=0;j<per_edge;++j) {
                const double t=double(j)/double(per_edge),p[2]={a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t};
                wkb_result_fixture::Point q(2);std::memcpy(q.data(),p,16);dense.push_back(q);
            }
        }
        dense.push_back(ring.back());ring=dense;vertices=dense.size();
        dense_record.region=wkb_result_fixture::encode(tree,true,false,false);
    }
    auto dense=column(owner.get(),cuda_context,stream,{dense_record},1,true);
    const auto leading=rows/2;
    auto late=column(owner.get(),cuda_context,stream,records,rows,false,leading);
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>();auto keys=descriptor<cugeo_geometry_cuda_group_keys>();
    const std::vector<int64_t> values(region_count,7);const std::vector<uint8_t> valid(region_count,1);
    keys.values=values.data();keys.validity=valid.data();keys.rows=region_count;keys.version_hi=17;
    cugeo_geometry_cuda_index* raw_index=nullptr;
    check(cugeo_geometry_cuda_index_prepare(owner.get(),regions.get(),&keys,&raw_index,nullptr,&d),d);
    cugeo::geometry::cuda::index index(raw_index);auto info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(raw_index,&info,&d),d);
    auto point_info=descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(owner.get(),points.get(),&point_info,&d),d);
    auto request=descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.left_count=rows;request.expected_region_identity=info.region_identity;
    request.expected_key_version_hi=keys.version_hi;
    const auto hit=[&](uint64_t i) {return records[i%records.size()].matches[0];};
    const auto within=[&](uint64_t bytes,const char* call,auto run) {
        expect(cudaDeviceSynchronize()==cudaSuccess,"retire preceding pool releases");
        device_limit=allocator.live.load()+bytes+floor;allocator.budget=device_limit;
        const auto status=run();
        allocator.budget=UINT64_MAX;device_limit=UINT64_MAX;
        if (status) std::cerr<<call<<": status "<<status<<" under "<<bytes+floor<<" bytes\n";
        check(status,d);
    };
    auto scalar=descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
    scalar.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;scalar.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;scalar.point_count=rows;
    {
        // A Boolean mask holds a value and a validity byte per Point.
        cugeo_geometry_cuda_result* raw=nullptr;
        within(2*rows,"scalar mask",[&] {
            return cugeo_geometry_cuda_evaluate_scalar_region_points(owner.get(),points.get(),regions.get(),&scalar,&raw,nullptr,&d);
        });
        result output(raw);std::vector<uint8_t> values(rows),validity(rows);
        check(cugeo_geometry_cuda_result_copy_booleans_host(raw,values.data(),validity.data(),rows,&d),d);
        for (uint64_t i=0;i<rows;++i)
            expect(bool(validity[i])==(records[i%records.size()].state!=CUGEO_GEOMETRY_CUDA_NULL) && (!validity[i] || bool(values[i])==hit(i)),
                   "budgeted scalar mask against pinned PostGIS");
    }
    {
        // Decoded Region coordinates take 32 bytes per vertex.
        uint64_t count=UINT64_MAX,expected=0;
        for (uint64_t i=leading;i<rows;++i) expected+=hit(i-leading);
        within(32*vertices,"late scalar Region",[&] {
            return cugeo_geometry_cuda_count_scalar_region_points(owner.get(),late.get(),dense.get(),&scalar,&count,nullptr,&d);
        });
        expect(count==expected,"a Region first demanded by a later window against pinned PostGIS");
    }
    for (uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
        std::vector<uint64_t> expected;
        for (uint64_t i=0;i<rows;++i) if (hit(i)==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS)) expected.push_back(i);
        // A count and a selection flag per left row, and the selected rows.
        auto selection=request;selection.consumer=consumer;cugeo_geometry_cuda_result* raw=nullptr;
        within(16*rows+8*expected.size(),consumer==CUGEO_GEOMETRY_CUDA_EXISTS ? "EXISTS" : "NOT_EXISTS",[&] {
            return cugeo_geometry_cuda_execute_prepared(owner.get(),points.get(),raw_index,&selection,&raw,nullptr,&d);
        });
        result output(raw);auto extent=descriptor<cugeo_geometry_cuda_result_info>();
        check(cugeo_geometry_cuda_result_get_info(raw,&extent,&d),d);
        std::vector<uint64_t> actual(extent.length);
        check(cugeo_geometry_cuda_result_copy_selection_host(raw,actual.data(),actual.size(),&d),d);
        expect(actual==expected,"budgeted selection rows against pinned PostGIS");
    }
    {
        // A count and a first region per Point; the multi-match Points, their
        // offsets and every matching region row.
        uint64_t multi=0;
        for (uint64_t i=0;i<rows;++i) multi+=hit(i);
        auto classify=descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
        classify.spatial=request;classify.spatial.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;classify.expected_point_identity=point_info.identity;
        auto telemetry=descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();cugeo_geometry_cuda_result* raw=nullptr;
        within(12*rows+8*(2*multi+1)+8*multi*region_count,"classification",[&] {
            return cugeo_geometry_cuda_classify_prepared_point_regions_device(owner.get(),points.get(),raw_index,&classify,&raw,&telemetry,nullptr,&d);
        });
        classifications(raw,stream,records,0,rows,region_count,0);
    }
    }
    expect(allocator.live==0 && allocator.outstanding()==0,"allocator final lifetime");
    expect(cuStreamDestroy(stream_owner.release())==CUDA_SUCCESS,"producer stream release");
}
int main(int argc,char** argv) {
    const std::vector<std::string> args(argv+1,argv+argc);
    const auto usage=[&] {
        std::cerr<<"usage: "<<argv[0]<<" [--late-demand | --paged-order | --rows R [--operation 0|1|2] |"
                   " --measure R [TILE [REGIONS [WORK]]]]\n";
        return 2;
    };
    // The whole of `text` as a positive decimal integer, else nullopt.
    const auto number=[](const std::string& text) -> std::optional<uint64_t> {
        uint64_t value=0;
        const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),value);
        if (error!=std::errc{} || end!=text.data()+text.size() || value==0) return std::nullopt;
        return value;
    };
    try {
        if (args==std::vector<std::string>{"--late-demand"}) {
            late_demand(4096,uint64_t(1)<<20);
            return 0;
        }
        if (args==std::vector<std::string>{"--paged-order"}) {
            paged_order(uint64_t(1)<<18,3);
            return 0;
        }
        const bool measurement=!args.empty() && args[0]=="--measure";
        const bool sized=!args.empty() && args[0]=="--rows";
        if (!args.empty() && !measurement && !sized) return usage();
        if (sized && args.size()!=2 && !(args.size()==4 && args[2]=="--operation")) return usage();
        if (measurement && (args.size()<2 || args.size()>5)) return usage();
        std::optional<size_t> only_operation;
        if (sized && args.size()==4) {
            if (args[3]!="0" && args[3]!="1" && args[3]!="2") return usage();
            only_operation=size_t(args[3][0]-'0');
        }
        std::vector<uint64_t> values;
        for (size_t i=1;i<args.size() && !(sized && i>=2);++i) {
            const auto value=number(args[i]);
            if (!value) return usage();
            values.push_back(*value);
        }
        const auto value=[&](size_t i,uint64_t fallback) {return i<values.size() ? values[i] : fallback;};
        run(value(0,65537),!measurement,value(1,4096),value(2,5),value(3,4096),only_operation);
        return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
