// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace cugeo::geometry::cuda;
#define EXPECT(x) do { if (!(x)) throw std::runtime_error("line "+std::to_string(__LINE__)+": " #x); } while (0)
#define CUDA(x) EXPECT((x)==cudaSuccess)
namespace {
constexpr size_t spare=13;
constexpr uint8_t byte_poison=0xa5;
constexpr uint64_t row_poison=0xa5a5a5a5a5a5a5a5ull;
constexpr int64_t value_poison=INT64_MIN+101;
using Key=std::pair<bool,int64_t>;
using Bag=std::map<Key,int64_t>;
using Pair=std::pair<uint64_t,uint64_t>;
template<class T> void tail(const std::vector<T>& values,size_t begin,T poison) {
    EXPECT(std::all_of(values.begin()+begin,values.end(),[&](T x){return x==poison;}));
}
using cugeo::geometry::cuda::test_support::options;
struct Fixture {
    static constexpr uint64_t points=9,regions=5,parts=4,vertices=20;
    std::vector<double> xy=std::vector<double>((points+spare)*4,std::numeric_limits<double>::quiet_NaN());
    std::vector<double> rings=std::vector<double>((vertices+spare)*4,std::numeric_limits<double>::quiet_NaN());
    std::vector<uint8_t> ps=std::vector<uint8_t>(points+spare,byte_poison),pd=ps;
    std::vector<uint8_t> zs=std::vector<uint8_t>(regions+spare,byte_poison),zd=zs,zf=zs,valid=zs;
    std::vector<uint64_t> rp=std::vector<uint64_t>(regions+1+spare,UINT64_MAX);
    std::vector<uint64_t> pr=std::vector<uint64_t>(parts+1+spare,UINT64_MAX),rc=pr;
    std::vector<int64_t> keys=std::vector<int64_t>(regions+spare,value_poison);
    cugeo_geometry_cuda_geometry_desc p=descriptor<cugeo_geometry_cuda_geometry_desc>(),z=p;
    Fixture() {
        const double coordinates[points][2]={{.5,.5},{0,0},{1.5,1.5},{2.5,2.5},{4.5,4.5},{9,9},{0,0},{0,0},{1,1}};
        for(size_t i=0;i<points;++i) {xy[4*i]=coordinates[i][0];xy[4*i+1]=coordinates[i][1];ps[i]=2;pd[i]=0;}
        ps[6]=0;ps[7]=1;xy[24]=xy[25]=xy[28]=xy[29]=std::numeric_limits<double>::quiet_NaN();
        for(size_t i=0;i<regions;++i) {zs[i]=i==4 ? 0 : 2;zd[i]=0;zf[i]=3;rp[i]=std::min(i,size_t(parts));}
        rp[regions]=parts;
        for(size_t i=0;i<=parts;++i) {pr[i]=i;rc[i]=i*5;}
        const double lows[parts]={0,1,4,0};
        for(size_t i=0;i<parts;++i) {
            const auto low=lows[i],high=low+2;
            const double ring[10]={low,low,high,low,high,high,low,high,low,low};
            for(size_t j=0;j<5;++j) {rings[20*i+4*j]=ring[2*j];rings[20*i+4*j+1]=ring[2*j+1];}
        }
        keys[0]=keys[3]=INT64_MIN;keys[1]=INT64_MAX;keys[2]=INT64_MAX;keys[4]=INT64_MIN;
        valid[0]=valid[1]=valid[3]=1;valid[2]=valid[4]=0;
        p.kind=CUGEO_GEOMETRY_CUDA_POINT;p.rows=p.vertices=points;p.coordinate_stride_bytes=32;
        p.coordinates=xy.data();p.coordinates_bytes=points*32;p.states=ps.data();p.states_bytes=points;p.dimensions=pd.data();p.dimensions_bytes=points;
        p.identity={1,0,1,0,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,4326};
        z.kind=CUGEO_GEOMETRY_CUDA_REGION;z.rows=regions;z.parts=z.rings=parts;z.vertices=vertices;z.coordinate_stride_bytes=32;
        z.coordinates=rings.data();z.coordinates_bytes=vertices*32;z.states=zs.data();z.states_bytes=regions;
        z.dimensions=zd.data();z.dimensions_bytes=regions;z.families=zf.data();z.families_bytes=regions;
        z.row_parts=rp.data();z.row_parts_bytes=(regions+1)*8;z.part_rings=pr.data();z.part_rings_bytes=(parts+1)*8;
        z.ring_coordinates=rc.data();z.ring_coordinates_bytes=(parts+1)*8;z.identity={2,0,2,0,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,4326};
    }
    cugeo_geometry_cuda_group_keys grouping(bool all_null=false) {
        for(size_t i=0;i<regions;++i) valid[i]=all_null ? 0 : (i==0||i==1||i==3);
        auto k=descriptor<cugeo_geometry_cuda_group_keys>();k.rows=regions;k.values=keys.data();k.validity=valid.data();k.version_hi=all_null ? 12 : 11;return k;
    }
    bool hit(size_t point,size_t region) const {
        if(ps[point]!=2 || zs[region]!=2)return false;
        const double low=region==1 ? 1 : region==2 ? 4 : 0;
        return xy[4*point]>=low && xy[4*point]<=low+2 && xy[4*point+1]>=low && xy[4*point+1]<=low+2;
    }
    std::vector<Pair> pairs() const {
        std::vector<Pair> out;for(size_t i=0;i<points;++i)for(size_t j=0;j<regions;++j)if(hit(i,j))out.emplace_back(i,j);return out;
    }
    Bag bag() const {Bag out;for(auto pair:pairs())++out[{bool(valid[pair.second]),valid[pair.second] ? keys[pair.second] : 0}];return out;}
};
cugeo_geometry_cuda_prepared_request query(const cugeo::geometry::cuda::index& index,uint32_t consumer) {
    const auto m=info(index);auto r=descriptor<cugeo_geometry_cuda_prepared_request>();r.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    r.consumer=consumer;r.left_count=Fixture::points;r.expected_region_identity=m.region_identity;
    r.expected_key_version_hi=m.key_version_hi;r.expected_key_version_lo=m.key_version_lo;return r;
}
Bag counts(const result& output) {
    const auto n=info(output).length;std::vector<int64_t> keys(n+spare,value_poison),values(n+spare,value_poison);
    std::vector<uint8_t> valid(n+spare,byte_poison);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    if(n) {EXPECT(cugeo_geometry_cuda_result_copy_counts_host(output.get(),keys.data(),valid.data(),values.data(),n-1,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY);
        tail(keys,0,value_poison);tail(valid,0,byte_poison);tail(values,0,value_poison);}
    check(cugeo_geometry_cuda_result_copy_counts_host(output.get(),keys.data(),valid.data(),values.data(),keys.size(),&d),d);
    Bag bag;for(size_t i=0;i<n;++i) {EXPECT(valid[i]<=1 && values[i]>0);EXPECT(bag.emplace(Key{bool(valid[i]),valid[i] ? keys[i] : 0},values[i]).second);}
    // Invalid key payloads have no documented value; only their validity and
    // associated nonnullable count participate in comparisons.
    tail(keys,n,value_poison);tail(valid,n,byte_poison);tail(values,n,value_poison);return bag;
}
void export_contracts() {
    Fixture f;auto c=create_context(options());auto p=upload(c,f.p),z=upload(c,f.z);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    // Backing arrays have adversarial tails, but descriptors require exact
    // logical byte lengths. Overdeclaring capacity is not an accepted signature.
    auto over=f.p;++over.states_bytes;cugeo_geometry_cuda_geometry* rejected=nullptr;
    EXPECT(cugeo_geometry_cuda_geometry_upload(c.get(),&over,&rejected,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected);
    std::vector<uint64_t> targets(Fixture::points+spare,UINT64_MAX-1);
    const uint64_t declared[]={0,0,1,1,2,0,0,0,UINT64_MAX};std::copy(std::begin(declared),std::end(declared),targets.begin());
    auto r=descriptor<cugeo_geometry_cuda_pairs_request>();r.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;r.targets=targets.data();r.target_count=Fixture::points;
    auto booleans=evaluate_pairs(c,p,z,r);const auto n=info(booleans).length;EXPECT(n==Fixture::points);
    std::vector<uint8_t> values(n+spare,byte_poison),valid(n+spare,byte_poison);
    EXPECT(cugeo_geometry_cuda_result_copy_booleans_host(booleans.get(),values.data(),valid.data(),n-1,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY);
    tail(values,0,byte_poison);tail(valid,0,byte_poison);
    check(cugeo_geometry_cuda_result_copy_booleans_host(booleans.get(),values.data(),valid.data(),values.size(),&d),d);
    for(size_t i=0;i<n;++i) {const bool present=f.ps[i]!=0 && targets[i]!=UINT64_MAX;
        EXPECT(valid[i]==present);if(present)EXPECT(values[i]==f.hit(i,targets[i]));}
    tail(values,n,byte_poison);tail(valid,n,byte_poison);
    // A NULL region and a missing row both publish NULL, independently of the
    // already exercised NULL point and typed-empty point.
    targets[Fixture::points-1]=4;
    booleans=evaluate_pairs(c,p,z,r);std::fill(values.begin(),values.end(),byte_poison);std::fill(valid.begin(),valid.end(),byte_poison);
    check(cugeo_geometry_cuda_result_copy_booleans_host(booleans.get(),values.data(),valid.data(),values.size(),&d),d);
    for(size_t i=0;i<n;++i) {const bool present=f.ps[i]!=0 && targets[i]!=UINT64_MAX && f.zs[targets[i]]!=0;
        EXPECT(valid[i]==present);if(present)EXPECT(values[i]==f.hit(i,targets[i]));}
    tail(values,n,byte_poison);tail(valid,n,byte_poison);
    for(bool all_null:{false,true}) {
        auto index=prepare(c,z,f.grouping(all_null));auto grouped=execute_prepared(c,p,index,query(index,CUGEO_GEOMETRY_CUDA_COUNT_ROWS));EXPECT(counts(grouped)==f.bag());
        for(uint32_t consumer:{CUGEO_GEOMETRY_CUDA_EXISTS,CUGEO_GEOMETRY_CUDA_NOT_EXISTS}) {
            auto selected=execute_prepared(c,p,index,query(index,consumer));const auto size=info(selected).length;
            std::vector<uint64_t> actual(size+spare,row_poison),expected;
            for(size_t i=0;i<Fixture::points;++i) {bool any=false;for(size_t j=0;j<Fixture::regions;++j)any|=f.hit(i,j);if(any==(consumer==CUGEO_GEOMETRY_CUDA_EXISTS))expected.push_back(i);}
            if(size) {EXPECT(cugeo_geometry_cuda_result_copy_selection_host(selected.get(),actual.data(),size-1,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY);tail(actual,0,row_poison);}
            check(cugeo_geometry_cuda_result_copy_selection_host(selected.get(),actual.data(),actual.size(),&d),d);
            EXPECT(size==expected.size() && std::equal(expected.begin(),expected.end(),actual.begin()));tail(actual,size,row_poison);
        }
        auto cursor=create_cursor(c,p,index,query(index,CUGEO_GEOMETRY_CUDA_EMIT_PAIRS));std::vector<Pair> actual;
        do {
            auto batch=next(cursor,5);const auto size=info(batch).length;std::vector<uint64_t> left(size+spare,row_poison),right(size+spare,row_poison);
            if(size) {EXPECT(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(),left.data(),right.data(),size-1,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY);tail(left,0,row_poison);tail(right,0,row_poison);}
            check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(),left.data(),right.data(),left.size(),&d),d);
            for(size_t i=0;i<size;++i)actual.emplace_back(left[i],right[i]);tail(left,size,row_poison);tail(right,size,row_poison);
        } while(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
        EXPECT(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE);std::sort(actual.begin(),actual.end());EXPECT(actual==f.pairs());
        auto empty=next(cursor,3);std::vector<uint64_t> left(spare,row_poison),right=left;
        check(cugeo_geometry_cuda_result_copy_pairs_host(empty.get(),left.data(),right.data(),spare,&d),d);tail(left,0,row_poison);tail(right,0,row_poison);
    }
    auto empty_desc=f.p;empty_desc.rows=empty_desc.vertices=0;empty_desc.coordinates=nullptr;empty_desc.coordinates_bytes=0;
    empty_desc.states=empty_desc.dimensions=nullptr;empty_desc.states_bytes=empty_desc.dimensions_bytes=0;
    auto empty_points=upload(c,empty_desc);r.targets=nullptr;r.target_count=0;
    auto no_booleans=evaluate_pairs(c,empty_points,z,r);EXPECT(info(no_booleans).length==0);
    std::fill(values.begin(),values.end(),byte_poison);std::fill(valid.begin(),valid.end(),byte_poison);
    check(cugeo_geometry_cuda_result_copy_booleans_host(no_booleans.get(),values.data(),valid.data(),values.size(),&d),d);tail(values,0,byte_poison);tail(valid,0,byte_poison);
    auto index=prepare(c,z,f.grouping());auto empty_request=query(index,CUGEO_GEOMETRY_CUDA_COUNT_ROWS);empty_request.left_count=0;
    EXPECT(counts(execute_prepared(c,empty_points,index,empty_request)).empty());
    empty_request.consumer=CUGEO_GEOMETRY_CUDA_EXISTS;auto no_rows=execute_prepared(c,empty_points,index,empty_request);EXPECT(info(no_rows).length==0);
    std::vector<uint64_t> no_row_ids(spare,row_poison);check(cugeo_geometry_cuda_result_copy_selection_host(no_rows.get(),no_row_ids.data(),no_row_ids.size(),&d),d);tail(no_row_ids,0,row_poison);
}
using cugeo::geometry::cuda::test_support::Device;
// The fixture's first `rows` Points as a geoarrow.point struct<x, y> column in
// device memory written on `producer`: NULL rows (state 0) are cleared in the
// validity bitmap and EMPTY rows carry NaN XY, so import reproduces f.ps. The
// import waits for the producer through sync_event.
struct PointColumn {
    Device x,y,validity;std::vector<double> hx,hy;uint64_t bits=0;std::string metadata;cudaEvent_t ready=nullptr;
    ArrowSchema sx{},sy{},top{};ArrowArray ax{},ay{},at{};ArrowSchema* schema_children[2]{&sx,&sy};ArrowArray* array_children[2]{&ax,&ay};
    const void* x_buffers[2]{};const void* y_buffers[2]{};const void* top_buffers[1]{};ArrowDeviceArray array{};
    PointColumn(const Fixture& f,uint64_t rows,cudaStream_t producer,double pending=std::numeric_limits<double>::quiet_NaN())
        :x(rows*8),y(rows*8),validity(8) {
        // Host sources are members: the copies are asynchronous on producer.
        hx.resize(rows);hy.resize(rows);int64_t nulls=0;
        for(uint64_t i=0;i<rows;++i) {hx[i]=f.xy[4*i];hy[i]=f.xy[4*i+1];if(f.ps[i])bits|=uint64_t(1)<<i;else ++nulls;}
        if(rows && !std::isnan(pending)) hx[0]=hy[0]=pending;
        if(rows) {CUDA(cudaMemcpyAsync(x.pointer,hx.data(),rows*8,cudaMemcpyHostToDevice,producer));
                  CUDA(cudaMemcpyAsync(y.pointer,hy.data(),rows*8,cudaMemcpyHostToDevice,producer));}
        CUDA(cudaMemcpyAsync(validity.pointer,&bits,8,cudaMemcpyHostToDevice,producer));
        const auto put=[&](const std::string& text){const auto n=int32_t(text.size());metadata.append(reinterpret_cast<const char*>(&n),4);metadata+=text;};
        const int32_t entries=1;metadata.append(reinterpret_cast<const char*>(&entries),4);put("ARROW:extension:name");put("geoarrow.point");
        const auto release_schema=[](ArrowSchema* v){v->release=nullptr;};const auto release_array=[](ArrowArray* v){v->release=nullptr;};
        sx.format=sy.format="g";sx.name="x";sy.name="y";sx.release=sy.release=top.release=release_schema;
        top.format="+s";top.name="geometry";top.flags=ARROW_FLAG_NULLABLE;top.metadata=metadata.data();top.n_children=2;top.children=schema_children;
        x_buffers[1]=x.pointer;y_buffers[1]=y.pointer;top_buffers[0]=nulls ? validity.pointer : nullptr;
        ax.length=ay.length=at.length=int64_t(rows);ax.n_buffers=ay.n_buffers=2;at.n_buffers=1;at.null_count=nulls;
        ax.buffers=x_buffers;ay.buffers=y_buffers;at.buffers=top_buffers;at.n_children=2;at.children=array_children;
        ax.release=ay.release=at.release=release_array;
        array.array=at;array.device_type=ARROW_DEVICE_CUDA;array.device_id=0;
        CUDA(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    }
    ~PointColumn(){if(ready)cudaEventDestroy(ready);}
    geometry import(const context& c,const cugeo_geometry_cuda_geometry_identity& identity,cudaStream_t producer) {
        CUDA(cudaEventRecord(ready,producer));array.sync_event=&ready;
        auto desc=descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();desc.kind=CUGEO_GEOMETRY_CUDA_POINT;desc.schema=&top;desc.array=&array;desc.identity=identity;
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_geometry* raw=nullptr;check(cugeo_geometry_cuda_geometry_import_arrow_device(c.get(),&desc,&raw,nullptr,&d),d);
        return geometry(raw);
    }
};
using cugeo::geometry::cuda::test_support::memory;
void geometry_row_state_contracts() {
    Fixture f;CUDA(cudaSetDevice(0));cudaStream_t consumer=nullptr,producer=nullptr;
    CUDA(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking));CUDA(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
    auto c=create_context(options());auto d=descriptor<cugeo_geometry_cuda_diagnostic>();auto p=upload(c,f.p),z=upload(c,f.z);
    auto empty=f.p;empty.rows=empty.vertices=0;empty.coordinates=nullptr;empty.coordinates_bytes=0;
    empty.states=empty.dimensions=nullptr;empty.states_bytes=empty.dimensions_bytes=0;auto zero=upload(c,empty);
    auto empty_region=f.z;empty_region.rows=empty_region.parts=empty_region.rings=empty_region.vertices=0;
    empty_region.coordinates=nullptr;empty_region.coordinates_bytes=0;empty_region.states=empty_region.dimensions=empty_region.families=nullptr;
    empty_region.states_bytes=empty_region.dimensions_bytes=empty_region.families_bytes=0;
    empty_region.row_parts_bytes=empty_region.part_rings_bytes=empty_region.ring_coordinates_bytes=8;auto zero_region=upload(c,empty_region);
    const auto before=memory(c);cugeo_geometry_cuda_device_lease *point_lease=nullptr,*region_lease=nullptr,*zero_lease=nullptr,*zero_region_lease=nullptr;
    auto point_view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();auto region_view=point_view,zero_view=point_view,zero_region_view=point_view;
    EXPECT(cugeo_geometry_cuda_geometry_borrow_row_states_device(p.get(),nullptr,&point_view,&point_lease,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !point_lease);
    EXPECT(cugeo_geometry_cuda_geometry_borrow_row_states_device(p.get(),CU_STREAM_LEGACY,&point_view,&point_lease,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !point_lease);
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(p.get(),reinterpret_cast<CUstream>(consumer),&point_view,&point_lease,&d),d);
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(z.get(),reinterpret_cast<CUstream>(consumer),&region_view,&region_lease,&d),d);
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(zero.get(),reinterpret_cast<CUstream>(consumer),&zero_view,&zero_lease,&d),d);
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(zero_region.get(),reinterpret_cast<CUstream>(consumer),&zero_region_view,&zero_region_lease,&d),d);
    EXPECT(point_view.kind==CUGEO_GEOMETRY_CUDA_POINT && region_view.kind==CUGEO_GEOMETRY_CUDA_REGION && point_view.encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8);
    EXPECT(point_view.length==Fixture::points && point_view.bytes==Fixture::points && point_view.states);
    EXPECT(region_view.length==Fixture::regions && region_view.bytes==Fixture::regions && region_view.states);
    EXPECT(!zero_view.length && !zero_view.bytes && !zero_view.states);
    EXPECT(zero_region_view.kind==CUGEO_GEOMETRY_CUDA_REGION && !zero_region_view.length && !zero_region_view.bytes && !zero_region_view.states);
    EXPECT(memory(c).host_reserved_bytes==before.host_reserved_bytes+4*16);
    CUcontext native=nullptr,foreign_context=nullptr;int32_t ordinal=-1;check(cugeo_geometry_cuda_context_cuda_identity(c.get(),&native,&ordinal,&d),d);
    EXPECT(cuCtxCreate(&foreign_context,nullptr,0,ordinal)==CUDA_SUCCESS);CUstream foreign_stream=nullptr;EXPECT(cuStreamCreate(&foreign_stream,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS);
    EXPECT(cuCtxSetCurrent(native)==CUDA_SUCCESS);cugeo_geometry_cuda_device_lease* foreign_lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    auto foreign_view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();EXPECT(cugeo_geometry_cuda_geometry_borrow_row_states_device(p.get(),foreign_stream,&foreign_view,&foreign_lease,&d)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !foreign_lease);
    EXPECT(cuCtxSetCurrent(foreign_context)==CUDA_SUCCESS);EXPECT(cuStreamDestroy(foreign_stream)==CUDA_SUCCESS);EXPECT(cuCtxDestroy(foreign_context)==CUDA_SUCCESS);EXPECT(cuCtxSetCurrent(native)==CUDA_SUCCESS);
    std::vector<uint8_t> point_states(Fixture::points),region_states(Fixture::regions);
    CUDA(cudaMemcpyAsync(point_states.data(),point_view.states,point_states.size(),cudaMemcpyDeviceToHost,consumer));
    CUDA(cudaMemcpyAsync(region_states.data(),region_view.states,region_states.size(),cudaMemcpyDeviceToHost,consumer));
    p.reset();z.reset();zero.reset();zero_region.reset();c.reset();
    check(cugeo_geometry_cuda_device_lease_release(point_lease,&d),d);check(cugeo_geometry_cuda_device_lease_release(region_lease,&d),d);check(cugeo_geometry_cuda_device_lease_release(zero_lease,&d),d);check(cugeo_geometry_cuda_device_lease_release(zero_region_lease,&d),d);
    EXPECT(std::equal(point_states.begin(),point_states.end(),f.ps.begin()) && std::equal(region_states.begin(),region_states.end(),f.zs.begin()));

    auto probe_context=create_context(options());auto probe_geometry=upload(probe_context,f.p);const auto geometry_host_bytes=memory(probe_context).host_reserved_bytes;
    probe_geometry.reset();probe_context.reset();auto cap_options=options();cap_options.host_output_bytes=std::max<uint64_t>(1,geometry_host_bytes);
    auto cap_context=create_context(cap_options);auto cap_geometry=upload(cap_context,f.p);const auto cap_before=memory(cap_context);
    auto cap_view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();cugeo_geometry_cuda_device_lease* cap_lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    EXPECT(cugeo_geometry_cuda_geometry_borrow_row_states_device(cap_geometry.get(),reinterpret_cast<CUstream>(consumer),&cap_view,&cap_lease,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !cap_lease);
    EXPECT(memory(cap_context).host_reserved_bytes==cap_before.host_reserved_bytes);cap_geometry.reset();cap_context.reset();
    cap_options.host_output_bytes+=16;auto retry_context=create_context(cap_options);auto retry_geometry=upload(retry_context,f.p);const auto retry_before=memory(retry_context);
    cap_view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();check(cugeo_geometry_cuda_geometry_borrow_row_states_device(retry_geometry.get(),reinterpret_cast<CUstream>(consumer),&cap_view,&cap_lease,&d),d);
    EXPECT(memory(retry_context).host_reserved_bytes==retry_before.host_reserved_bytes+16);check(cugeo_geometry_cuda_device_lease_release(cap_lease,&d),d);
    EXPECT(memory(retry_context).host_reserved_bytes==retry_before.host_reserved_bytes);retry_geometry.reset();retry_context.reset();

    // GeoArrow-imported geometry exports its provider-owned state span; the
    // lease keeps it readable after the geometry and context are released.
    auto imported_context=create_context(options());PointColumn column(f,f.points,producer),zero_column(f,0,producer);
    auto imported_geometry=column.import(imported_context,f.p.identity,producer);
    auto imported_view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();cugeo_geometry_cuda_device_lease* imported_lease=nullptr;
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(imported_geometry.get(),reinterpret_cast<CUstream>(consumer),&imported_view,&imported_lease,&d),d);
    EXPECT(imported_view.states && imported_view.length==f.points);
    auto zero_identity=f.p.identity;zero_identity.hi=zero_identity.assurance_hi=zero_identity.hi+1;
    auto imported_zero=zero_column.import(imported_context,zero_identity,producer);
    auto imported_zero_view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();cugeo_geometry_cuda_device_lease* imported_zero_lease=nullptr;
    check(cugeo_geometry_cuda_geometry_borrow_row_states_device(imported_zero.get(),reinterpret_cast<CUstream>(consumer),&imported_zero_view,&imported_zero_lease,&d),d);
    EXPECT(!imported_zero_view.length && !imported_zero_view.bytes && !imported_zero_view.states);
    imported_geometry.reset();imported_zero.reset();imported_context.reset();std::fill(point_states.begin(),point_states.end(),byte_poison);
    CUDA(cudaMemcpyAsync(point_states.data(),imported_view.states,point_states.size(),cudaMemcpyDeviceToHost,consumer));
    check(cugeo_geometry_cuda_device_lease_release(imported_lease,&d),d);check(cugeo_geometry_cuda_device_lease_release(imported_zero_lease,&d),d);EXPECT(std::equal(point_states.begin(),point_states.end(),f.ps.begin()));
    CUDA(cudaStreamDestroy(producer));CUDA(cudaStreamDestroy(consumer));
}
__global__ void produce(double* x,double* y) {x[0]=.5;y[0]=.5;}
__global__ void consume(cugeo_geometry_cuda_cuda_result_view view,int64_t* keys,uint8_t* valid,int64_t* counts) {
    for(uint64_t i=threadIdx.x;i<view.length;i+=blockDim.x) {
        valid[i]=view.validity[i];counts[i]=view.counts[i];
        // NULL key payloads are unspecified, so never dereference them.
        if(valid[i])keys[i]=static_cast<const int64_t*>(view.values)[i];
    }
}
void grouped_device_chain(bool retain_cleanup_observer) {
    Fixture f;CUDA(cudaSetDevice(0));cudaStream_t producer=nullptr,consumer=nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));CUDA(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking));
    auto c=create_context(options());auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    // The producer's pending XY (99, 99) for row 0 is overwritten by a kernel
    // queued after it; the import must wait for both through sync_event.
    PointColumn column(f,f.points,producer,99);
    produce<<<1,1,0,producer>>>(static_cast<double*>(column.x.pointer),static_cast<double*>(column.y.pointer));CUDA(cudaGetLastError());
    auto p=column.import(c,f.p.identity,producer);
    const auto geometry_metadata=info(c,p);
    EXPECT(geometry_metadata.kind==CUGEO_GEOMETRY_CUDA_POINT && geometry_metadata.rows==Fixture::points && geometry_metadata.vertices==Fixture::points);
    EXPECT(geometry_metadata.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT && geometry_metadata.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
    EXPECT(geometry_metadata.allocation_evidence==CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN);
    EXPECT(geometry_metadata.owned_device_bytes);
    auto z=upload(c,f.z);auto index=prepare(c,z,f.grouping());auto grouped=execute_prepared(c,p,index,query(index,CUGEO_GEOMETRY_CUDA_COUNT_ROWS));
    const auto expected=f.bag();const auto metadata=info(grouped);EXPECT(counts(grouped)==expected);
    auto view=descriptor<cugeo_geometry_cuda_cuda_result_view>();cugeo_geometry_cuda_device_lease* lease=nullptr;
    check(cugeo_geometry_cuda_result_borrow_device(grouped.get(),reinterpret_cast<CUstream>(consumer),&view,&lease,&d),d);
    EXPECT(view.kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS && view.provider==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP && view.length==expected.size() && view.capacity>=view.length && view.values && view.validity && view.counts);
    // Release unused inputs before the consumer warmup. VMM unmaps between
    // warmup and the gated launch can make initcheck synchronize that launch.
    // The result and lease alone retain the published output allocations.
    p.reset();z.reset();index.reset();
    // Capture the actual lease-pinned context reservations before the delayed
    // gate. Private provider metadata is distinct from result export capacity.
    auto pinned=descriptor<cugeo_geometry_cuda_memory_info>();check(cugeo_geometry_cuda_context_get_memory_info(c.get(),&pinned,&d),d);
    EXPECT(pinned.owned_device_bytes==metadata.owned_device_bytes && pinned.host_reserved_bytes>=metadata.host_output_bytes);
    Device output_keys((view.length+spare)*8),output_valid(view.length+spare),output_counts((view.length+spare)*8);
    // Load/instrument this exact consumer kernel before a host callback blocks
    // its stream. First-use module loading may otherwise wait on that callback.
    // Re-poison every output afterward: warmup cannot satisfy the assertions.
    consume<<<1,32,0,consumer>>>(view,static_cast<int64_t*>(output_keys.pointer),static_cast<uint8_t*>(output_valid.pointer),static_cast<int64_t*>(output_counts.pointer));
    CUDA(cudaGetLastError());CUDA(cudaStreamSynchronize(consumer));
    CUDA(cudaMemsetAsync(output_keys.pointer,0xa5,(view.length+spare)*8,consumer));CUDA(cudaMemsetAsync(output_valid.pointer,0xa5,view.length+spare,consumer));CUDA(cudaMemsetAsync(output_counts.pointer,0xa5,(view.length+spare)*8,consumer));
    auto observer=c.get();if(retain_cleanup_observer)cugeo_geometry_cuda_context_retain(observer);
    cugeo::geometry::cuda::test_support::StreamGate gate(consumer,std::chrono::seconds(5));
    gate.wait_entered();

    consume<<<1,32,0,consumer>>>(view,static_cast<int64_t*>(output_keys.pointer),static_cast<uint8_t*>(output_valid.pointer),static_cast<int64_t*>(output_counts.pointer));CUDA(cudaGetLastError());
    cudaEvent_t done=nullptr;CUDA(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));CUDA(cudaEventRecord(done,consumer));
    const bool entered=gate.wait_entered();grouped.reset();c.reset();
    // The lease keeps the context alive; this borrowed pointer is consulted only
    // before releasing that lease. No extra parent retain in the first pass.
    auto memory=descriptor<cugeo_geometry_cuda_memory_info>();const auto memory_status=cugeo_geometry_cuda_context_get_memory_info(observer,&memory,&d);
    const bool pending_consumer=cudaEventQuery(done)==cudaErrorNotReady;
    std::atomic<bool> releasing{false},released{false};cugeo_geometry_cuda_status release_status=-1;
    std::thread releaser([&]{auto diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>();releasing=true;release_status=cugeo_geometry_cuda_device_lease_release(lease,&diagnostic);released=true;});
    while(!releasing)std::this_thread::yield();std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const bool blocked=!released;gate.open();releaser.join();
    EXPECT(entered && !gate.expired() && pending_consumer && blocked && release_status==CUGEO_GEOMETRY_CUDA_SUCCESS);
    EXPECT(memory_status==CUGEO_GEOMETRY_CUDA_SUCCESS && memory.owned_device_bytes==pinned.owned_device_bytes && memory.host_reserved_bytes==pinned.host_reserved_bytes);
    CUDA(cudaEventSynchronize(done));
    std::vector<uint64_t> keys(view.length+spare,row_poison),values(view.length+spare,row_poison);std::vector<uint8_t> valid(view.length+spare,byte_poison);
    CUDA(cudaMemcpy(keys.data(),output_keys.pointer,keys.size()*8,cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(values.data(),output_counts.pointer,values.size()*8,cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(valid.data(),output_valid.pointer,valid.size(),cudaMemcpyDeviceToHost));
    Bag actual;for(size_t i=0;i<view.length;++i){EXPECT(valid[i]<=1 && values[i]>0 && values[i]<=INT64_MAX);EXPECT(actual.emplace(Key{bool(valid[i]),valid[i] ? static_cast<int64_t>(keys[i]) : 0},static_cast<int64_t>(values[i])).second);}
    EXPECT(actual==expected);tail(keys,view.length,row_poison);tail(values,view.length,row_poison);tail(valid,view.length,byte_poison);
    if(retain_cleanup_observer) {check(cugeo_geometry_cuda_context_get_memory_info(observer,&memory,&d),d);EXPECT(memory.owned_device_bytes==0 && memory.host_reserved_bytes==0);cugeo_geometry_cuda_context_release(observer);}
    CUDA(cudaEventDestroy(done));CUDA(cudaStreamDestroy(producer));CUDA(cudaStreamDestroy(consumer));
}
void metadata_rejections() {
    auto o=options();o.profile=99;cugeo_geometry_cuda_context* invalid=reinterpret_cast<cugeo_geometry_cuda_context*>(1);auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
    EXPECT(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&o,&invalid,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !invalid && std::strcmp(d.message,"unsupported semantic profile")==0);
    Fixture f;auto c=create_context(options());auto bad=f.p;bad.coordinates=reinterpret_cast<const double*>(uintptr_t(8));bad.states=bad.dimensions=reinterpret_cast<const uint8_t*>(uintptr_t(8));
    cugeo_geometry_cuda_geometry* output=nullptr;bad.rows=bad.vertices=UINT64_MAX;
    EXPECT(cugeo_geometry_cuda_geometry_upload(c.get(),&bad,&output,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !output);
    bad.rows=bad.vertices=INT64_MAX;EXPECT(cugeo_geometry_cuda_geometry_upload(c.get(),&bad,&output,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !output);
    bad=f.z;bad.rows=INT64_MAX;bad.parts=bad.rings=bad.vertices=0;bad.coordinates=nullptr;bad.coordinates_bytes=0;
    bad.states=bad.dimensions=bad.families=reinterpret_cast<const uint8_t*>(uintptr_t(8));bad.states_bytes=bad.dimensions_bytes=bad.families_bytes=INT64_MAX;
    bad.row_parts=bad.part_rings=bad.ring_coordinates=reinterpret_cast<const uint64_t*>(uintptr_t(8));bad.row_parts_bytes=UINT64_MAX;bad.part_rings_bytes=bad.ring_coordinates_bytes=8;
    EXPECT(cugeo_geometry_cuda_geometry_upload(c.get(),&bad,&output,&d)==CUGEO_GEOMETRY_CUDA_CAPACITY && !output);
}
}
int main() {
    try {metadata_rejections();export_contracts();geometry_row_state_contracts();grouped_device_chain(false);grouped_device_chain(true);
        std::cout<<"public output contracts: Boolean/count/selection/pair poisoned exports; exact input spans and inactive tails; nullable/extreme groups; delayed grouped consumer after parent release; cleanup and metadata rejection: PASS\n";
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
