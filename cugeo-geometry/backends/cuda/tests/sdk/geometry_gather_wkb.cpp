// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/stream_recorder.hpp"
#include "tests/sdk/wkb_result_fixture.hpp"
#include "tests/sdk/geometry_spans.hpp"
#include "src/api/api_internal.hpp"
#include "src/providers/cuda_cpp_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace cugeo::geometry::cuda;
using cugeo::geometry::cuda::descriptor;
using cugeo::geometry::cuda::test_support::Device;
struct Row { std::array<uint64_t,4> bits;unsigned valid;bool selected;uint8_t state;const char* wire; };
struct DistanceCase { const char* name;std::array<uint64_t,4> bits;bool failed;uint64_t result;const char* message; };
struct Captured { const char* name;cugeo_geometry_cuda_geometry_constructor operation;std::array<bool,4> scalar;std::vector<Row> rows; };
#include "../geometry/fixtures/constructor-rows.hpp"
struct Expected { std::string wire;uint8_t state; };
void expect(bool ok,const std::string& why) { if (!ok) throw std::runtime_error(why); }
void cuda(cudaError_t code) { if (code) throw std::runtime_error(cudaGetErrorString(code)); }
std::vector<uint8_t> unhex(const std::string& hex) {
    std::vector<uint8_t> bytes;
    for (size_t i=0;i<hex.size();i+=2) bytes.push_back(uint8_t(std::stoul(hex.substr(i,2),nullptr,16)));
    return bytes;
}
struct Fixture {
    context owner;
    cudaStream_t stream{};
    CUcontext native{};int32_t ordinal{};
    cugeo_geometry_cuda_diagnostic d=descriptor<cugeo_geometry_cuda_diagnostic>();
    static cugeo_geometry_cuda_context_options options(uint64_t budget) {
        auto result=cugeo::geometry::cuda::test_support::options();result.owned_device_bytes=budget;return result;
    }
    explicit Fixture(uint64_t budget=512ull<<20):owner(create_context(options(budget))) {
        cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cugeo_geometry_cuda_context_cuda_identity(owner.get(),&native,&ordinal,&d),d);
    }
    ~Fixture() { cudaStreamDestroy(stream); }
    operator cugeo_geometry_cuda_context*() const { return owner.get(); }
};
template<class T> void upload(Fixture& f,Device& d,const std::vector<T>& v) {
    if (!v.empty()) cuda(cudaMemcpyAsync(d.pointer,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice,f.stream));
}
template<class T> std::vector<T> read(Fixture& f,const T* p,size_t n) {
    std::vector<T> v(n);
    if (n) cuda(cudaMemcpyAsync(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost,f.stream));
    cuda(cudaStreamSynchronize(f.stream));return v;
}
cugeo_geometry_cuda_geometry_identity identity(int32_t srid=0) {
    cugeo_geometry_cuda_geometry_identity id{};id.lo=71;id.srid=srid;return id;
}
std::vector<Expected> decoded_rows() {
    std::ifstream in(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR)+"/tests/geometry/fixtures/empty-members-wkb.tsv");
    std::string line;expect(bool(std::getline(in,line)),"reference header");
    std::vector<Expected> out;
    while (std::getline(in,line)) {
        std::istringstream cells(line);std::vector<std::string> c;
        for (std::string value;std::getline(cells,value,'\t');) c.push_back(value);
        expect(c.size()==12,"complete reference row");
        out.push_back({c[8],uint8_t(c[4]=="t" ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY)});
    }
    expect(!out.empty(),"nonempty captured member corpus");
    out.push_back({{},CUGEO_GEOMETRY_CUDA_NULL});return out;
}
geometry decode(Fixture& f,const std::vector<Expected>& rows,uint32_t kind=CUGEO_GEOMETRY_CUDA_ANY,int32_t srid=0) {
    std::vector<int32_t> offsets{0};std::vector<uint8_t> payload,valid((rows.size()+7)/8);
    for (size_t i=0;i<rows.size();++i) {
        auto bytes=unhex(rows[i].wire);payload.insert(payload.end(),bytes.begin(),bytes.end());
        offsets.push_back(int32_t(payload.size()));if (rows[i].state!=CUGEO_GEOMETRY_CUDA_NULL) valid[i/8]|=1u<<(i%8);
    }
    auto request=descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();request.kind=kind;request.identity=identity(srid);
    request.rows=rows.size();request.offsets=offsets.data();request.offsets_bytes=offsets.size()*4;
    request.payload=payload.data();request.payload_bytes=payload.size();
    request.validity=valid.data();request.validity_bytes=valid.size();request.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    cugeo_geometry_cuda_geometry* raw=nullptr;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(f,&request,&raw,nullptr,&f.d),f.d);return geometry(raw);
}
std::pair<geometry,std::vector<Expected>> constructed(Fixture& f) {
    std::vector<uint64_t> x,y;std::vector<uint8_t> valid_x,valid_y,demand;
    std::vector<Expected> expected;
    for (const auto& c:constructors) if (c.operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT)
        for (const auto& row:c.rows) {
            x.push_back(row.bits[0]);y.push_back(row.bits[1]);
            valid_x.push_back(bool(row.valid&1));valid_y.push_back(bool(row.valid&2));
            demand.push_back(row.selected);expected.push_back({row.wire ? row.wire : "",row.state});
        }
    Device dx(x.size()*8),dy(y.size()*8),vx(x.size()),vy(y.size()),selected(x.size());
    upload(f,dx,x);upload(f,dy,y);upload(f,vx,valid_x);upload(f,vy,valid_y);upload(f,selected,demand);
    auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
    request.rows=x.size();request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;request.identity=identity();
    request.cuda_context=f.native;request.device_ordinal=f.ordinal;request.producer_stream=reinterpret_cast<CUstream>(f.stream);
    for (unsigned i=0;i<2;++i) {
        auto& c=request.ordinates[i];c=descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
        c.length=x.size();c.values_bytes=x.size()*8;c.values=static_cast<double*>((i ? dy : dx).pointer);
        c.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;c.validity=static_cast<uint8_t*>((i ? vy : vx).pointer);
        c.validity_bytes=x.size();
    }
    request.selected=static_cast<uint8_t*>(selected.pointer);request.selected_bytes=x.size();
    cugeo_geometry_cuda_geometry* raw=nullptr;check(cugeo_geometry_cuda_geometry_construct_device(f,&request,&raw,nullptr,&f.d),f.d);
    return {geometry(raw),expected};
}
// The union of the present-row masks of `sources`, which a gather of no row keeps.
std::pair<uint32_t,uint32_t> present(Fixture& f,const std::vector<cugeo_geometry_cuda_geometry*>& sources) {
    std::pair<uint32_t,uint32_t> masks{};
    for (auto* source:sources) {
        auto info=descriptor<cugeo_geometry_cuda_geometry_info>();check(cugeo_geometry_cuda_geometry_get_info(f,source,&info,&f.d),f.d);
        masks.first|=info.present_family_mask;masks.second|=info.present_axes_mask;
    }
    return masks;
}
void compare(Fixture& f,cugeo_geometry_cuda_geometry* g,const std::vector<Expected>& expected,int32_t srid=0,
             std::pair<uint32_t,uint32_t> sources_present={}) {
    auto info=descriptor<cugeo_geometry_cuda_geometry_info>();check(cugeo_geometry_cuda_geometry_get_info(f,g,&info,&f.d),f.d);
    expect(info.kind==CUGEO_GEOMETRY_CUDA_WKB && info.rows==expected.size() && info.identity.srid==srid,"gather kind/rows/CRS");
    auto view=descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();cugeo_geometry_cuda_device_lease* lease=nullptr;
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(g,reinterpret_cast<CUstream>(f.stream),&view,&lease,&f.d),f.d);
    const auto& c=view.geometry;
    const auto offsets=read(f,c.wkb_offsets,expected.size()+1);
    const auto payload=read(f,c.wkb_payload,c.wkb_payload_bytes);
    const auto states=read(f,c.states,expected.size());
    const auto axes=read(f,c.dimensions,expected.size());const auto families=read(f,c.families,expected.size());
    const auto claims=read(f,c.wkb_nan_points,c.wkb_nan_points_bytes/8);
    check(cugeo_geometry_cuda_device_lease_release(lease,&f.d),f.d);
    std::vector<uint64_t> wanted_claims;
    cugeo_geometry_cuda_geometry_info wanted{};
    std::tie(wanted.present_family_mask,wanted.present_axes_mask)=sources_present;
    uint64_t wanted_fields=0,wanted_max_fields=0;
    for (size_t i=0;i<expected.size();++i) {
        expect(states[i]==expected[i].state,"reference row state at "+std::to_string(i));
        if (states[i]==CUGEO_GEOMETRY_CUDA_NULL) {
            wanted.axes_mask|=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
            expect(offsets[i]==offsets[i+1] && axes[i]==CUGEO_GEOMETRY_CUDA_XY && families[i]==0,"NULL row has no payload/type");
            continue;
        }
        wkb_result_fixture::Reader actual{{payload.begin()+offsets[i],payload.begin()+offsets[i+1]}};
        wkb_result_fixture::Reader reference{unhex(expected[i].wire)};
        const auto a=actual.geometry(srid),e=reference.geometry(srid);
        wanted.family_mask|=1u<<(e.family-1);wanted.axes_mask|=1u<<e.axes;
        wanted.present_family_mask|=1u<<(e.family-1);wanted.present_axes_mask|=1u<<e.axes;
        uint64_t row_fields=0;
        wkb_result_fixture::visit(e,[&](const auto& path,const auto& leaf) {
            ++row_fields;
            if (leaf.family!=1) ++row_fields;
            if (leaf.family==1 || leaf.family==2) row_fields+=!leaf.rings[0].empty();
            if (leaf.family==3) for (const auto& ring:leaf.rings) row_fields+=1+!ring.empty();
            if (leaf.family>3) return;
            ++wanted.parts;
            uint64_t vertices=0;
            for (const auto& ring:leaf.rings) vertices+=ring.size();
            if (leaf.family==1) {
                const auto nan=[](uint64_t b) {return (b&0x7fffffffffffffffULL)>0x7ff0000000000000ULL;};
                if (!(path.empty() && expected[i].state==CUGEO_GEOMETRY_CUDA_NONEMPTY) &&
                        nan(leaf.rings[0][0][0]) && nan(leaf.rings[0][0][1])) vertices=0;
            }
            wanted.vertices+=vertices;wanted.empty_parts+=vertices==0;
            if (leaf.family==3) wanted.rings+=leaf.rings.size();
        });
        wanted_fields+=row_fields;wanted_max_fields=std::max(wanted_max_fields,row_fields);
        expect(actual.pos==actual.data.size() && wkb_result_fixture::key(a,false)==wkb_result_fixture::key(e,false),
               "exact reference row/ordinate/member association at "+std::to_string(i));
        expect(axes[i]==e.axes && families[i]==e.family,"reference axes/family");
        if (states[i]==CUGEO_GEOMETRY_CUDA_NONEMPTY && e.family==1) {
            const auto& p=e.rings[0][0];
            auto nan=[](uint64_t b) {return (b&0x7fffffffffffffffULL)>0x7ff0000000000000ULL;};
            if (nan(p[0]) && nan(p[1])) wanted_claims.push_back(offsets[i]);
        }
    }
    expect(claims==wanted_claims,"NONEMPTY NaN-Point facts retain selected occurrences");
    {
        std::lock_guard<std::mutex> lock(g->owner->mutex);
        const auto* native=static_cast<const cugeo_geometry_cuda::cuda_cpp::Geometry*>(g->state);
        expect(native && native->wkb,"WKB provider storage");
        const auto& summary=native->wkb->summary;
        // src/io/wkb_states.h: cugeo_geometry_cuda_cpp_wkb_summary defines the field inventory.
        expect(summary.fields==wanted_fields && summary.max_fields==wanted_max_fields,
               "WKB field inventory matches independent reference trees");
    }
    expect(info.parts==wanted.parts && info.empty_parts==wanted.empty_parts && info.rings==wanted.rings &&
           info.vertices==wanted.vertices && info.family_mask==wanted.family_mask && info.axes_mask==wanted.axes_mask &&
           info.wkb_payload_bytes==payload.size(),"published inventory and masks match independent reference trees");
    expect(info.present_family_mask==wanted.present_family_mask && info.present_axes_mask==wanted.present_axes_mask,
           "present-row masks leave out the NULL rows");
}
geometry gather(Fixture& f,const std::vector<cugeo_geometry_cuda_geometry*>& handles,const std::vector<uint64_t>& rows,
                const std::vector<uint32_t>& sources,uint32_t flags=0,int32_t srid=0,cugeo_geometry_cuda_status want=CUGEO_GEOMETRY_CUDA_SUCCESS,
                bool late=false) {
    Device dr(rows.size()*8),ds(sources.size()*4);upload(f,dr,rows);upload(f,ds,sources);
    auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();request.count=rows.size();
    request.rows=static_cast<uint64_t*>(dr.pointer);request.rows_bytes=rows.size()*8;
    request.source_of=static_cast<uint32_t*>(ds.pointer);request.source_of_bytes=sources.size()*4;
    request.flags=flags;request.identity=identity(srid);request.cuda_context=f.native;request.device_ordinal=f.ordinal;
    request.producer_stream=reinterpret_cast<CUstream>(f.stream);cugeo_geometry_cuda_geometry* raw=nullptr;
    if (late && !rows.empty()) {
        cuda(cudaStreamSynchronize(f.stream));
        cugeo::geometry::cuda::test_support::StreamGate gate(f.stream);
        cuda(cudaMemcpyAsync(dr.pointer,rows.data(),rows.size()*8,cudaMemcpyHostToDevice,f.stream));
        expect(gate.wait_entered(),"late producer gate entered");
        auto pending=std::async(std::launch::async,[&] {return cugeo_geometry_cuda_geometry_gather_device(f,handles.data(),handles.size(),&request,&raw,nullptr,&f.d);});
        const auto state=pending.wait_for(std::chrono::milliseconds(50));gate.open();
        const auto status=pending.get();expect(state==std::future_status::timeout && !gate.expired(),"gather waits for producer");
        expect(status==want,f.d.message);
    } else {
        const auto before=cugeo::geometry::cuda::test_support::device_to_host_copies();
        const auto submitted=cugeo::geometry::cuda::test_support::stream_activity.sequence;
        auto stats=descriptor<cugeo_geometry_cuda_stats>();
        expect(cugeo_geometry_cuda_geometry_gather_device(f,handles.data(),handles.size(),&request,&raw,&stats,&f.d)==want,f.d.message);
        if (want==CUGEO_GEOMETRY_CUDA_SUCCESS) {
            // geometry_operations.h: successful WKB gather has one sizing/facts readback.
            const auto copies=cugeo::geometry::cuda::test_support::device_to_host_copies()-before;
            expect(copies.copies==1,"WKB gather reads sizing and output facts together once: got "+std::to_string(copies.copies));
            expect(stats.scalar_reads==copies.copies && stats.d2h_bytes==copies.bytes,"gather reports actual readbacks");
            const auto& activity=cugeo::geometry::cuda::test_support::stream_activity;
            expect(activity.last_kernel>submitted && activity.last_wait>activity.last_enqueue,
                   "geometry_operations.h: gather completes its last enqueue before sources may be released");
        }
    }
    expect((raw!=nullptr)==(want==CUGEO_GEOMETRY_CUDA_SUCCESS),"failure publishes no geometry");return geometry(raw);
}
geometry labeled(Fixture& f,cugeo_geometry_cuda_geometry* source,int32_t srid) {
    auto view=descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();cugeo_geometry_cuda_device_lease* lease=nullptr;
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(source,reinterpret_cast<CUstream>(f.stream),&view,&lease,&f.d),f.d);
    auto spans=view.geometry;spans.identity=identity(srid);
    const auto shape=cugeo::geometry::cuda::sdk_test::fill_shape(spans,{view.family_mask,view.axes_mask},f.native,
                                                     reinterpret_cast<CUstream>(f.stream),f.ordinal);
    cugeo_geometry_cuda_geometry* out=nullptr;
    const auto status=cugeo_geometry_cuda_geometry_fill_device(f,&shape,cugeo::geometry::cuda::sdk_test::fill_from_spans,&spans,&out,nullptr,&f.d);
    check(cugeo_geometry_cuda_device_lease_release(lease,&f.d),f.d);check(status,f.d);return geometry(out);
}

void timing() {
    Fixture f;auto [wkb,wire]=constructed(f);const auto reference=decoded_rows();auto normal=decode(f,reference);
    std::vector<uint64_t> indices;std::vector<uint32_t> normal_source;
    for (size_t i=0;i<reference.size();++i) {indices.push_back(i);normal_source.push_back(1);}
    auto encoded=gather(f,{wkb.get(),normal.get()},indices,normal_source);compare(f,encoded.get(),reference);
    for (uint64_t count:{1024,65536,262144}) {
        std::vector<uint64_t> rows;std::vector<uint32_t> sources;std::vector<Expected> expected;
        for (uint64_t i=0;i<count;++i) {
            const auto source=uint32_t(i%2);
            const auto row=(count-i+i/7)%(source ? reference.size() : wire.size());
            rows.push_back(row);sources.push_back(source);expected.push_back(source ? reference[row] : wire[row]);
        }
        Device dr(count*8),ds(count*4);upload(f,dr,rows);upload(f,ds,sources);cuda(cudaStreamSynchronize(f.stream));
        auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();request.count=count;
        request.rows=static_cast<uint64_t*>(dr.pointer);request.rows_bytes=count*8;
        request.source_of=static_cast<uint32_t*>(ds.pointer);request.source_of_bytes=count*4;
        request.identity=identity();request.cuda_context=f.native;request.device_ordinal=f.ordinal;
        request.producer_stream=reinterpret_cast<CUstream>(f.stream);
        std::array<std::vector<double>,2> times;std::array<double,2> first{};
        std::array<geometry,2> outputs;std::array<cugeo_geometry_cuda_stats,2> stats{descriptor<cugeo_geometry_cuda_stats>(),descriptor<cugeo_geometry_cuda_stats>()};
        for (int round=-2;round<7;++round) for (unsigned step=0;step<2;++step) {
            const auto route=(step+unsigned(round+2)%2)%2;
            cugeo_geometry_cuda_geometry* handles[]{wkb.get(),route==0 ? normal.get() : encoded.get()};
            outputs[route].reset();cugeo_geometry_cuda_geometry* raw=nullptr;
            const auto start=std::chrono::steady_clock::now();
            const auto status=cugeo_geometry_cuda_geometry_gather_device(f,handles,2,&request,&raw,&stats[route],&f.d);
            const auto stop=std::chrono::steady_clock::now();check(status,f.d);outputs[route].reset(raw);
            const auto ms=std::chrono::duration<double,std::milli>(stop-start).count();
            if (round==-2) first[route]=ms;
            if (round>=0) times[route].push_back(ms);
        }
        for (unsigned route=0;route<2;++route) {
            compare(f,outputs[route].get(),expected);
            auto t=times[route];std::sort(t.begin(),t.end());const auto& st=stats[route];
            std::cout<<"rows="<<count<<" route="<<(route==0 ? "mixed" : "same_wkb")
                     <<" first_ms="<<first[route]<<" median_ms="<<t[t.size()/2]
                     <<" min_ms="<<t.front()<<" max_ms="<<t.back()<<" samples="<<t.size()
                     <<" kernels="<<st.kernel_launches<<" primitives="<<st.primitive_calls
                     <<" retained="<<st.retained_bytes<<" scratch="<<st.scratch_bytes<<'\n';
        }
    }
}

void allocation_failure() {
    Fixture f(64ull<<20);auto [wkb,wire]=constructed(f);auto normal=decode(f,decoded_rows());
    const auto before=cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes;
    std::vector<uint64_t> rows(1u<<20,0);std::vector<uint32_t> sources(rows.size());
    for (size_t i=0;i<rows.size();++i) sources[i]=i%2;
    gather(f,{wkb.get(),normal.get()},rows,sources,0,0,CUGEO_GEOMETRY_CUDA_CAPACITY);
    expect(cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes==before,
           "mixed allocation refusal releases unpublished buffers");
}

void correctness() {
    Fixture f;const auto before=cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes;
    {
        auto [wkb,wire]=constructed(f);const auto reference=decoded_rows();auto normal=decode(f,reference);
        std::ifstream points(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR)+"/tests/geometry/fixtures/point-windows.tsv");
        std::vector<Expected> point_rows;
        for (std::string line;std::getline(points,line);) {
            std::istringstream cells(line);unsigned ord,state;std::string hex;
            expect(bool(cells>>ord>>hex>>state),"complete reference Point row");
            point_rows.push_back({hex=="-" ? "" : hex,uint8_t(state)});
        }
        expect(!point_rows.empty(),"nonempty captured Point corpus");
        auto point=decode(f,point_rows,CUGEO_GEOMETRY_CUDA_POINT);
        for (bool reverse:{false,true}) {
            std::vector<cugeo_geometry_cuda_geometry*> handles=reverse ? std::vector<cugeo_geometry_cuda_geometry*>{normal.get(),point.get(),wkb.get()}
                                                       : std::vector<cugeo_geometry_cuda_geometry*>{wkb.get(),point.get(),normal.get()};
            std::vector<std::vector<Expected>> inputs=reverse ? std::vector<std::vector<Expected>>{reference,point_rows,wire}
                                                             : std::vector<std::vector<Expected>>{wire,point_rows,reference};
            std::vector<uint64_t> rows;std::vector<uint32_t> sources;std::vector<Expected> expected;
            const auto count=std::max<size_t>(4097,3*std::max({inputs[0].size(),inputs[1].size(),inputs[2].size()})+37);
            for (size_t i=0;i<count;++i) {
                const auto source=uint32_t(i%3);
                const auto row=inputs[source].size()-1-(i/3)%inputs[source].size();
                rows.push_back(row);sources.push_back(source);expected.push_back(inputs[source][row]);
                if (i%23==0) {
                    rows.push_back(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);sources.push_back(source);
                    expected.push_back({{},CUGEO_GEOMETRY_CUDA_NULL});
                }
            }
            auto out=gather(f,handles,rows,sources,0,0,CUGEO_GEOMETRY_CUDA_SUCCESS,true);compare(f,out.get(),expected);
            auto empty=gather(f,handles,{},{});
            const auto kept=present(f,handles);
            expect(kept.first!=0,"the sources hold present rows");
            compare(f,empty.get(),{},0,kept);
            auto nulls=gather(f,handles,{CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW,CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW},{0,2});
            compare(f,nulls.get(),{{{},CUGEO_GEOMETRY_CUDA_NULL},{{},CUGEO_GEOMETRY_CUDA_NULL}});
            gather(f,handles,{0},{0},CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT,0,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
            gather(f,handles,{0},{0},CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT,0,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
            gather(f,handles,{0},{0},0,4326,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
            gather(f,handles,{0},{3},0,0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
            gather(f,handles,{uint64_t(inputs[0].size())},{0},0,0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
        }
        {
            auto labeled_wkb=labeled(f,wkb.get(),4326);auto labeled_normal=decode(f,reference,CUGEO_GEOMETRY_CUDA_ANY,4326);
            auto crs=gather(f,{labeled_normal.get(),labeled_wkb.get()},{0,0,1},{0,1,0},0,4326);
            compare(f,crs.get(),{reference[0],wire[0],reference[1]},4326);
        }
        {
            auto points_only=gather(f,{normal.get(),wkb.get()},{0,0},{1,1});
            Device map(16);upload(f,map,std::vector<uint64_t>{1,0});
            auto request=descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();request.count=2;
            request.rows=static_cast<uint64_t*>(map.pointer);request.rows_bytes=16;
            request.cuda_context=f.native;request.producer_stream=reinterpret_cast<CUstream>(f.stream);
            request.device_ordinal=f.ordinal;cugeo_geometry_cuda_result* raw=nullptr;
            check(cugeo_geometry_cuda_gather_point_coordinates_device(f,points_only.get(),&request,&raw,nullptr,&f.d),f.d);
            result measured(raw);std::array<double,2> x{},y{};std::array<uint8_t,2> valid{};
            check(cugeo_geometry_cuda_result_copy_point_coordinates_host(raw,x.data(),y.data(),valid.data(),2,&f.d),f.d);
            for (size_t i=0;i<2;++i) {
                uint64_t xb=0,yb=0;std::memcpy(&xb,&x[i],8);std::memcpy(&yb,&y[i],8);
                expect(valid[i] && xb==constructors[0].rows[0].bits[0] && yb==constructors[0].rows[0].bits[1],
                       "Point consumer admits selected Point rows beside an unselected Multi source");
            }
            auto zero_point=decode(f,{},CUGEO_GEOMETRY_CUDA_POINT);auto zero_wkb=gather(f,{wkb.get()},{},{});
            compare(f,zero_wkb.get(),{},0,present(f,{wkb.get()}));
            auto zero=gather(f,{zero_point.get(),zero_wkb.get()},{},{});
            compare(f,zero.get(),{},0,present(f,{wkb.get()}));
        }
        for (unsigned family:{4u,5u}) {
            const auto row=std::find_if(reference.begin(),reference.end(),[&](const Expected& e) {
                if (e.state!=CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
                wkb_result_fixture::Reader r{unhex(e.wire)};
                return r.geometry().family==family;
            });
            expect(row!=reference.end(),"captured nonempty Multi family for consumer refusal");
            const auto index=uint64_t(row-reference.begin());
            auto mixed=gather(f,{wkb.get(),normal.get()},{0,index},{0,1});
            compare(f,mixed.get(),{wire[0],*row});
            Device map(8);upload(f,map,std::vector<uint64_t>{1});
            auto request=descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();request.count=1;
            request.rows=static_cast<uint64_t*>(map.pointer);request.rows_bytes=8;
            request.cuda_context=f.native;request.producer_stream=reinterpret_cast<CUstream>(f.stream);
            request.device_ordinal=f.ordinal;cugeo_geometry_cuda_result* raw=nullptr;
            const auto status=cugeo_geometry_cuda_gather_point_coordinates_device(f,mixed.get(),&request,&raw,nullptr,&f.d);
            result refused(raw);
            expect(status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw,
                   "prepared-operand consumer refuses gathered Multi family "+std::to_string(family));
            raw=nullptr;
            const auto region_status=cugeo_geometry_cuda_region_selection_create_device(f,mixed.get(),&request,&raw,nullptr,&f.d);
            result refused_region(raw);
            expect(region_status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw,
                   "region consumer refuses gathered Multi family "+std::to_string(family));
        }
        {
            auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
            request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID;request.identity=identity();
            request.cuda_context=f.native;request.producer_stream=reinterpret_cast<CUstream>(f.stream);
            request.device_ordinal=f.ordinal;cugeo_geometry_cuda_geometry* raw=nullptr;
            check(cugeo_geometry_cuda_geometry_derive_device(f,wkb.get(),&request,&raw,nullptr,&f.d),f.d);
            geometry centroid(raw);
            auto info=descriptor<cugeo_geometry_cuda_geometry_info>();check(cugeo_geometry_cuda_geometry_get_info(f,raw,&info,&f.d),f.d);
            expect(info.kind==CUGEO_GEOMETRY_CUDA_POINT,"centroid produces decoded Points");
            std::vector<uint64_t> rows;std::vector<uint32_t> sources;
            // WKB reads all-NaN XY as EMPTY (SQL spatial extension 3.6.4), but a Point
            // with only one NaN or an infinite ordinate has no finite-XY region row.
            std::vector<uint64_t> kept,kept_rows,refused;std::vector<uint32_t> kept_sources;
            std::vector<Expected> region_wire;
            size_t nan_points=0;
            for (size_t i=0;i<wire.size();++i) {
                rows.push_back(i);sources.push_back(1);
                Expected want=wire[i];
                if (wire[i].state==CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                    wkb_result_fixture::Reader r{unhex(wire[i].wire)};
                    const auto p=r.geometry().rings[0][0];
                    const auto nan=[](uint64_t b) {return (b&0x7fffffffffffffffULL)>0x7ff0000000000000ULL;};
                    const auto finite=[](uint64_t b) {return (b&0x7ff0000000000000ULL)!=0x7ff0000000000000ULL;};
                    if (nan(p[0]) && nan(p[1])) {
                        ++nan_points;
                        want={"0101000000000000000000f87f000000000000f87f",CUGEO_GEOMETRY_CUDA_EMPTY};
                    } else if (!finite(p[0]) || !finite(p[1])) {
                        refused.push_back(i);
                        continue;
                    }
                }
                kept_rows.push_back(kept.size());kept_sources.push_back(1);
                kept.push_back(i);region_wire.push_back(want);
            }
            expect(nan_points!=0,"captured nonempty NaN-XY Points reach decoded gather");
            expect(!refused.empty(),"captured Points with one NaN or an infinite X or Y reach decoded gather");
            auto out=gather(f,{wkb.get(),centroid.get()},rows,sources);compare(f,out.get(),wire);
            auto region=gather(f,{centroid.get()},kept,{},CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT);
            auto region_out=gather(f,{wkb.get(),region.get()},kept_rows,kept_sources);
            compare(f,region_out.get(),region_wire);
            for (const auto row:refused)
                gather(f,{centroid.get()},{row},{},CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT,0,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        }
        auto owned=gather(f,{normal.get(),wkb.get()},{0,0,0},{1,0,1});
        auto expected=std::vector<Expected>{wire[0],reference[0],wire[0]};
        normal.reset();wkb.reset();point.reset();compare(f,owned.get(),expected);
    }
    expect(cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes==before,"last release restores owned bytes");
}
}
int main(int argc,char** argv) try {
    if (argc==2 && std::string(argv[1])=="--timing") timing();
    else {expect(argc==1,"unknown selector");correctness();allocation_failure();std::cout<<"mixed WKB gather: all reference rows passed\n";}
}
catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
