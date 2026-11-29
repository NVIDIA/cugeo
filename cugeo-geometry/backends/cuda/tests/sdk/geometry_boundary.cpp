// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Boundary against stored PostGIS EWKB: exact types, copied coordinate bits,
// sequence/member order, SRID and validity. Runs alone, mixed, selected and
// repeated device inputs, both normalized and WKB-owned, plus NULL/zero rows,
// rejected families/axes, collection storage facts and after-release export.
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "tests/sdk/wkb_result_fixture.hpp"
#include "boundary-records.hpp"
#ifdef CUGEO_GEOMETRY_CUDA_SOURCE_DIR
#include "src/api/api_internal.hpp"
#include "src/providers/cuda_cpp_internal.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <iostream>
#include <set>
#include <vector>

namespace {
using namespace cugeo::geometry::cuda;
using cugeo::geometry::cuda::descriptor;
using cugeo::geometry::cuda::test_support::Device;
namespace wire=wkb_result_fixture;
using Rows=std::vector<wire::Row>;
const boundary_fixture::Record& record(const std::string& name) {
    for (const auto& r:boundary_fixture::records) if (r.name==name) return r;
    throw std::runtime_error("missing stored record: "+name);
}
void expect(bool ok,const std::string& why) { wire::require(ok,why); }
wire::Row labeled(wire::Row row,int32_t srid) {
    const auto label=[&](auto&& self,wire::Tree& tree)->void {
        tree.srid=uint32_t(srid);for (auto& member:tree.members) self(self,member);
    };
    if (row) label(label,*row);
    return row;
}
void cuda(cudaError_t code) { if (code) throw std::runtime_error(cudaGetErrorString(code)); }
cugeo_geometry_cuda_geometry_identity identity(int32_t srid=3857,cugeo_geometry_cuda_srid_mode mode=CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
    return {100,2,100,2,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? 0 : srid,mode};
}
struct Fixture {
    context owner;
    cugeo_geometry_cuda_srid_mode mode=CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
    cudaStream_t stream{};
    CUcontext native{};int32_t ordinal{};
    cugeo_geometry_cuda_diagnostic diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>();
    explicit Fixture(cugeo_geometry_cuda_context_options options=cugeo::geometry::cuda::test_support::options()) : owner(create_context(options)) {
        cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cugeo_geometry_cuda_context_cuda_identity(owner.get(),&native,&ordinal,&diagnostic),diagnostic);
    }
    ~Fixture() { cudaStreamDestroy(stream); }
};
template<class T> void upload(Fixture& f,Device& d,const std::vector<T>& v) {
    if (!v.empty()) cuda(cudaMemcpyAsync(d.pointer,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice,f.stream));
}
template<class T> std::vector<T> read(Fixture& f,const void* p,size_t n) {
    std::vector<T> v(n);
    if (n) cuda(cudaMemcpyAsync(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost,f.stream));
    cuda(cudaStreamSynchronize(f.stream));return v;
}
geometry decode(Fixture& f,const Rows& rows,uint32_t kind=CUGEO_GEOMETRY_CUDA_ANY,int32_t srid=3857) {
    std::vector<uint8_t> payload,valid((rows.size()+7)/8);
    std::vector<int64_t> offsets{0};
    for (size_t i=0;i<rows.size();++i) {
        if (rows[i]) {
            const auto hex=wire::encode(*rows[i],true,false,f.mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE,true);
            for (size_t k=0;k<hex.size();k+=2) payload.push_back(uint8_t(std::stoul(hex.substr(k,2),nullptr,16)));
            valid[i/8]|=1u<<(i%8);
        }
        offsets.push_back(int64_t(payload.size()));
    }
    Device bytes(payload.size()),off(offsets.size()*8),mask(valid.size());
    upload(f,bytes,payload);upload(f,off,offsets);upload(f,mask,valid);
    auto request=descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
    request.kind=kind;request.rows=rows.size();
    request.flags=CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64|(f.mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID : 0);
    request.payload=static_cast<uint8_t*>(bytes.pointer);request.payload_bytes=payload.size();
    request.offsets=static_cast<const int32_t*>(off.pointer);request.offsets_bytes=offsets.size()*8;
    request.validity=static_cast<uint8_t*>(mask.pointer);request.validity_bytes=valid.size();
    request.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;request.identity=identity(srid,f.mode);
    request.cuda_context=f.native;request.device_ordinal=f.ordinal;
    request.producer_stream=reinterpret_cast<CUstream>(f.stream);
    cugeo_geometry_cuda_geometry* out=nullptr;
    check(cugeo_geometry_cuda_geometry_decode_wkb_device(f.owner.get(),&request,&out,nullptr,&f.diagnostic),f.diagnostic);
    return geometry(out);
}
struct Export {
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    cugeo_geometry_cuda_geometry_export_info info=descriptor<cugeo_geometry_cuda_geometry_export_info>();
    Export(Fixture& f,const geometry& g) {
        auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
        request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;request.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
        request.row_count=cugeo::geometry::cuda::info(f.owner,g).rows;
        check(cugeo_geometry_cuda_geometry_export_arrow_device(f.owner.get(),g.get(),&request,&schema,&array,&info,
                                                  nullptr,&f.diagnostic),f.diagnostic);
    }
    ~Export() { if (array.array.release) array.array.release(&array.array);if (schema.release) schema.release(&schema); }
    Rows rows(Fixture& f) const {
        const auto& a=array.array;
        expect(a.length>=0 && a.offset==0 && a.n_buffers==3,"WKB Arrow extent");
        const auto off=read<int64_t>(f,a.buffers[1],a.length+1);
        const auto bytes=read<uint8_t>(f,a.buffers[2],info.payload_bytes);
        const auto mask=a.buffers[0] ? read<uint8_t>(f,a.buffers[0],(a.length+7)/8) : std::vector<uint8_t>{};
        expect(off.front()==0 && off.back()==int64_t(bytes.size()),"WKB offsets cover payload");
        Rows out;
        for (int64_t i=0;i<a.length;++i) {
            expect(off[i]>=0 && off[i+1]>=off[i] && uint64_t(off[i+1])<=bytes.size(),"WKB row offsets");
            if (!mask.empty() && !(mask[i/8]>>(i%8)&1)) {out.emplace_back();continue;}
            wire::Reader reader{{bytes.begin()+off[i],bytes.begin()+off[i+1]}};
            auto tree=reader.geometry();
            expect(reader.pos==reader.data.size(),"complete typed WKB row");
            out.push_back(std::move(tree));
        }
        return out;
    }
};
void compare(const Rows& got,const Rows& expected) {
    expect(got.size()==expected.size(),"exact row count");
    for (size_t i=0;i<got.size();++i)
        expect(wire::equal(got[i],expected[i]),"typed geometry/coordinate/order/SRID/validity row "+std::to_string(i));
}
Rows exported(Fixture& f,const geometry& g) {return Export(f,g).rows(f);}
struct Derived {geometry output;cugeo_geometry_cuda_status status;};
Derived derive(Fixture& f,const geometry& g,const std::vector<uint8_t>& selected={},bool late=false,int32_t srid=3857,cugeo_geometry_cuda_stats* stats=nullptr) {
    Device mask(selected.size());
    auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BOUNDARY;request.identity=identity(srid,f.mode);
    request.cuda_context=f.native;request.device_ordinal=f.ordinal;request.producer_stream=reinterpret_cast<CUstream>(f.stream);
    request.selected=static_cast<uint8_t*>(mask.pointer);request.selected_bytes=selected.size();
    cugeo_geometry_cuda_geometry* out=reinterpret_cast<cugeo_geometry_cuda_geometry*>(&request);
    auto run=[&] {return cugeo_geometry_cuda_geometry_derive_device(f.owner.get(),g.get(),&request,&out,stats,&f.diagnostic);};
    cugeo_geometry_cuda_status status;
    if (late) {
        cuda(cudaStreamSynchronize(f.stream));
        cugeo::geometry::cuda::test_support::StreamGate gate(f.stream);
        upload(f,mask,selected);
        expect(gate.wait_entered(),"producer gate entered");
        auto pending=std::async(std::launch::async,run);
        const auto state=pending.wait_for(std::chrono::milliseconds(50));
        gate.open();status=pending.get();
        expect(state==std::future_status::timeout && !gate.expired(),"derive waits for producer selection");
    } else {upload(f,mask,selected);status=run();}
    expect(status ? out==nullptr : out!=nullptr,"failure publishes no output");
    geometry output(out);
    if (!status) {
        const auto metadata=cugeo::geometry::cuda::info(f.owner,output);
        expect(metadata.rows==cugeo::geometry::cuda::info(f.owner,g).rows && metadata.identity.srid==request.identity.srid &&
               metadata.identity.srid_mode==request.identity.srid_mode &&
               metadata.identity.hi==request.identity.hi && metadata.identity.lo==request.identity.lo,
               "row domain and output identity");
    }
    return {std::move(output),status};
}
geometry gather(Fixture& f,const std::vector<const geometry*>& inputs,const std::vector<uint64_t>& rows,
                const std::vector<uint32_t>& sources={},int32_t srid=3857) {
    std::vector<cugeo_geometry_cuda_geometry*> handles;for (auto g:inputs) handles.push_back(g->get());
    Device dr(rows.size()*8),ds(sources.size()*4);upload(f,dr,rows);upload(f,ds,sources);
    auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    request.count=rows.size();request.rows=static_cast<uint64_t*>(dr.pointer);request.rows_bytes=rows.size()*8;
    request.source_of=static_cast<uint32_t*>(ds.pointer);request.source_of_bytes=sources.size()*4;
    request.identity=identity(srid,f.mode);request.cuda_context=f.native;request.device_ordinal=f.ordinal;
    request.producer_stream=reinterpret_cast<CUstream>(f.stream);
    cugeo_geometry_cuda_geometry* out=nullptr;
    check(cugeo_geometry_cuda_geometry_gather_device(f.owner.get(),handles.data(),handles.size(),&request,&out,nullptr,&f.diagnostic),f.diagnostic);
    return geometry(out);
}
geometry relabel(Fixture& f,const geometry& input,int32_t srid) {
    auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
    request.identity=identity(srid);request.cuda_context=f.native;request.device_ordinal=f.ordinal;
    request.producer_stream=reinterpret_cast<CUstream>(f.stream);
    cugeo_geometry_cuda_geometry* raw=nullptr;
    check(cugeo_geometry_cuda_geometry_relabel_device(f.owner.get(),input.get(),&request,&raw,nullptr,&f.diagnostic),f.diagnostic);
    return geometry(raw);
}
geometry wkb_input(Fixture& f,Rows rows) {
    const auto count=rows.size();
    rows.push_back(wire::decode(record("multi_empty").output));
    auto storage=decode(f,rows);
    expect(cugeo::geometry::cuda::info(f.owner,storage).kind==CUGEO_GEOMETRY_CUDA_WKB,"collection transport reaches WKB storage");
    std::vector<uint64_t> selected;for (size_t i=0;i<count;++i) selected.push_back(i);
    auto input=gather(f,{&storage},selected);
    expect(cugeo::geometry::cuda::info(f.owner,input).kind==CUGEO_GEOMETRY_CUDA_WKB,"selected admitted rows retain WKB storage");
    return input;
}
bool empty_collections(Fixture& f,const geometry& g) {
    return cugeo::geometry::cuda::info(f.owner,g).storage_facts&CUGEO_GEOMETRY_CUDA_GEOMETRY_COLLECTION_ROOTS_EMPTY;
}
void summary_matches(Fixture& f,const geometry& output,const Rows& expected) {
    if (cugeo::geometry::cuda::info(f.owner,output).kind!=CUGEO_GEOMETRY_CUDA_WKB) return;
    auto witness=wkb_input(f,expected);
    const auto actual=cugeo::geometry::cuda::info(f.owner,output),validated=cugeo::geometry::cuda::info(f.owner,witness);
    expect(actual.parts==validated.parts && actual.empty_parts==validated.empty_parts &&
           actual.rings==validated.rings && actual.vertices==validated.vertices &&
           actual.wkb_payload_bytes==validated.wkb_payload_bytes && actual.family_mask==validated.family_mask &&
           actual.axes_mask==validated.axes_mask && actual.storage_facts==validated.storage_facts,
           "generated metadata matches validated independent Boundary witnesses");
    // A zero-row witness is a gather of no row, which keeps its sources'
    // present masks (cugeo_geometry_cuda_geometry_info), not those of rows it holds.
    expect(actual.rows ? actual.present_family_mask==validated.present_family_mask &&
                             actual.present_axes_mask==validated.present_axes_mask
                       : actual.present_family_mask==0 && actual.present_axes_mask==0,
           "present masks are those of the Boundary rows that are not NULL");
#ifdef CUGEO_GEOMETRY_CUDA_SOURCE_DIR
    std::lock_guard<std::mutex> lock(output.get()->owner->mutex);
    const auto& got=static_cast<const cugeo_geometry_cuda::cuda_cpp::Geometry*>(output.get()->state)->wkb->summary;
    const auto& want=static_cast<const cugeo_geometry_cuda::cuda_cpp::Geometry*>(witness.get()->state)->wkb->summary;
    // src/io/wkb_states.h: every summary field describes the produced records.
    expect(got.parts==want.parts && got.empty_parts==want.empty_parts && got.rings==want.rings &&
           got.vertices==want.vertices && got.payload_bytes==want.payload_bytes &&
           got.fields==want.fields && got.max_fields==want.max_fields && got.max_row_bytes==want.max_row_bytes &&
           got.root_facts==want.root_facts && got.axes_mask==want.axes_mask &&
           got.present_axes==want.present_axes,
           "generated summary matches validated independent Boundary witnesses");
#endif
}
void corpus(Fixture& f) {
    Rows inputs,answers;
    std::set<std::string> names;
    for (const auto& r:boundary_fixture::records) {
        expect(names.insert(r.name).second,"unique stored witness");
        const auto input=wire::decode(r.input),answer=wire::decode(r.output);
        inputs.push_back(input);answers.push_back(answer);
        const auto g=decode(f,{input});
        const auto result=derive(f,g);
        check(result.status,f.diagnostic);
        compare(exported(f,result.output),{answer});
        summary_matches(f,result.output,{answer});
        expect(empty_collections(f,result.output),"Boundary collection roots are EMPTY");
    }
    expect(!inputs.empty(),"nonempty stored inventory");
    for (bool wkb:{false,true}) {
        auto g=wkb ? wkb_input(f,inputs) : decode(f,inputs);
        std::vector<uint8_t> selected(inputs.size());Rows wanted=answers;
        for (size_t i=0;i<selected.size();++i) {selected[i]=i%3!=0;if (!selected[i]) wanted[i].reset();}
        auto stats=descriptor<cugeo_geometry_cuda_stats>();
        auto result=derive(f,g,selected,true,3857,&stats);
        check(result.status,f.diagnostic);g.reset();
        compare(exported(f,result.output),wanted);
        summary_matches(f,result.output,wanted);
        std::cout<<"PROFILE mixed wkb="<<wkb<<" reads="<<stats.scalar_reads<<" d2h="<<stats.d2h_bytes<<'\n';
        expect(empty_collections(f,result.output),"mixed selected collection fact");
    }
    std::vector<uint64_t> repeated;Rows wanted;
    for (size_t i=0;i<2049;++i) {const auto r=(i*7)%inputs.size();repeated.push_back(r);wanted.push_back(answers[r]);}
    auto g=decode(f,inputs);auto occurrences=gather(f,{&g},repeated);g.reset();
    const auto result=derive(f,occurrences);check(result.status,f.diagnostic);
    compare(exported(f,result.output),wanted);
    summary_matches(f,result.output,wanted);
    std::cout<<"PASS stored="<<names.size()<<" repeated="<<wanted.size()<<" selected normalized/WKB\n";
}
void empty_and_refused(Fixture& f) {
    for (auto kind:{CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_ANY}) for (size_t rows:{0u,3u}) {
        const auto g=decode(f,Rows(rows),kind);
        auto result=derive(f,g);check(result.status,f.diagnostic);
        compare(exported(f,result.output),Rows(rows));
        summary_matches(f,result.output,Rows(rows));
    }
    for (size_t rows:{0u,3u}) {
        const auto g=wkb_input(f,Rows(rows));
        auto result=derive(f,g);check(result.status,f.diagnostic);
        compare(exported(f,result.output),Rows(rows));
        summary_matches(f,result.output,Rows(rows));
    }
    const auto point=wire::decode(record("point").input);
    auto xyz=*point;xyz.axes=1;xyz.rings[0][0].push_back(0);
    const wire::Tree line{2,0,3857,{{{0,0},{0x3ff0000000000000ULL,0}}},{}};
    const wire::Tree collection{7,0,3857,{}, {*point}};
    for (const auto& wrong:Rows{xyz,line,collection}) {
        const auto g=decode(f,{point,wrong});
        auto result=derive(f,g);expect(result.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"selected unsupported family/axes");
        result=derive(f,g,{1,0});check(result.status,f.diagnostic);
        compare(exported(f,result.output),{wire::decode(record("point").output),{}});
        const auto mixed=decode(f,{wire::decode(record("hole").input),wrong,point,wrong});
        result=derive(f,mixed);
        expect(result.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,"row 1:"),
               "mixed Boundary names lowest unsupported row");
        result=derive(f,mixed,{1,0,1,1});
        expect(result.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,"row 3:"),
               "mixed Boundary suppression advances lowest unsupported row");
    }
    auto g=decode(f,{point});
    auto mismatch=derive(f,g,{},false,4326);expect(mismatch.status==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"Boundary SRID is unchanged");
    std::cout<<"PASS zero/all-NULL, selected refusals and SRID\n";
}
void collection_facts(Fixture& f) {
    const auto point=wire::decode(record("point").input);
    const wire::Tree bare{7,0,3857,{},{}},nonempty{7,0,3857,{}, {*point}};
    const wire::Tree empty{7,0,3857,{}, {bare,*wire::decode(record("point_empty").input)}};
    const auto g=decode(f,{empty,nonempty});
    expect(!empty_collections(f,g),"real nonempty collection prevents empty-only certification");
    const auto selected=gather(f,{&g},{0,0,UINT64_MAX});
    expect(empty_collections(f,selected),"selected storage certifies only its EMPTY roots");
    compare(exported(f,selected),{empty,empty,{}});
    const auto kept=gather(f,{&g},{1});
    expect(!empty_collections(f,kept),"nonempty collection survives gather without certification");
    compare(exported(f,kept),{nonempty});
    const auto boundary_input=decode(f,{wire::decode(record("multi_empty").input),point});
    auto result=derive(f,boundary_input);check(result.status,f.diagnostic);
    expect(empty_collections(f,result.output),"derived mixed empty collection fact");
    const auto mixed=gather(f,{&result.output,&kept},{0,0},{0,1});
    expect(!empty_collections(f,mixed),"mixing actual nonempty collection revokes certification");
    std::cout<<"PASS collection storage/selection facts\n";
}
geometry uploaded_points(Fixture& f,const std::vector<uint8_t>& states,const std::vector<uint8_t>& dimensions) {
    std::vector<double> coordinates(states.size()*4,0);
    auto input=descriptor<cugeo_geometry_cuda_geometry_desc>();input.kind=CUGEO_GEOMETRY_CUDA_POINT;input.rows=input.vertices=states.size();
    input.coordinates=coordinates.data();input.coordinates_bytes=coordinates.size()*8;input.coordinate_stride_bytes=32;
    input.states=states.data();input.states_bytes=states.size();input.dimensions=dimensions.data();input.dimensions_bytes=dimensions.size();
    input.identity=identity();cugeo_geometry_cuda_geometry* raw=nullptr;
    check(cugeo_geometry_cuda_geometry_upload(f.owner.get(),&input,&raw,&f.diagnostic),f.diagnostic);
    return geometry(raw);
}
void point_demand(Fixture& f) {
    for (size_t count:{8u,1048577u}) {
        std::vector<uint8_t> states(count,CUGEO_GEOMETRY_CUDA_NONEMPTY),dims(count,CUGEO_GEOMETRY_CUDA_XY),selected(count,1);
        states[0]=CUGEO_GEOMETRY_CUDA_NULL;dims[0]=CUGEO_GEOMETRY_CUDA_XYZ;states[1]=CUGEO_GEOMETRY_CUDA_EMPTY;dims[1]=CUGEO_GEOMETRY_CUDA_XYZ;
        dims[2]=CUGEO_GEOMETRY_CUDA_XYZM;selected[2]=0;dims[count-1]=CUGEO_GEOMETRY_CUDA_XYM;selected[count-1]=0;
        auto input=uploaded_points(f,states,dims);
        auto refused=derive(f,input,selected);
        expect(refused.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,"row 1:"),
               "selected non-XY EMPTY refuses at lowest demand row");
        selected[1]=0;
        auto stats=descriptor<cugeo_geometry_cuda_stats>();
        auto result=derive(f,input,selected,count==8,3857,&stats);check(result.status,f.diagnostic);
        auto view=descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();cugeo_geometry_cuda_device_lease* lease=nullptr;
        check(cugeo_geometry_cuda_geometry_borrow_row_states_device(result.output.get(),reinterpret_cast<CUstream>(f.stream),
              &view,&lease,&f.diagnostic),f.diagnostic);
        const auto actual=read<uint8_t>(f,view.states,count);
        check(cugeo_geometry_cuda_device_lease_release(lease,&f.diagnostic),f.diagnostic);
        for (size_t i=0;i<count;++i)
            expect(actual[i]==(states[i] && selected[i] ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NULL),"Point selection/NULL/EMPTY state");
        const auto info=cugeo::geometry::cuda::info(f.owner,result.output);
        expect(info.present_family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT && info.present_axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
               "present masks are those of the selected rows that are not NULL");
        // geometry_boundary.h: one fused Point publication and one UInt64 verdict, no scan.
        expect(stats.kernel_launches==1 && stats.primitive_calls==0 && stats.scalar_reads==1 && stats.d2h_bytes==8,
               "Point publication has no count/scan and reads only its verdict");
        std::cout<<"PASS Point rows="<<count<<" scratch="<<stats.scratch_bytes<<" launches="<<stats.kernel_launches
                 <<" primitives="<<stats.primitive_calls<<" d2h="<<stats.d2h_bytes<<'\n';
        selected[2]=1;selected[1]=1;
        refused=derive(f,input,selected);
        expect(refused.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,"row 1:"),
               "multiple non-XY rows name lowest demand row");
        selected[1]=0;
        refused=derive(f,input,selected);
        expect(refused.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,"row 2:"),
               "suppression advances lowest failing demand row");
        selected[2]=0;selected[count-1]=1;
        refused=derive(f,input,selected);
        expect(refused.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,("row "+std::to_string(count-1)+":").c_str()),
               "dimension validation covers the last grid-stride row");
    }
    auto nonxy=*wire::decode(record("point_empty").input);nonxy.axes=1;nonxy.rings[0][0].push_back(0);
    const Rows rows{nonxy,wire::decode(record("hole").input),wire::decode(record("point").input),{}};
    auto retained=wkb_input(f,rows);
    auto result=derive(f,retained);expect(result.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"retained non-XY EMPTY refuses");
    result=derive(f,retained,{0,1,1,1});check(result.status,f.diagnostic);
    compare(exported(f,result.output),{{},wire::decode(record("hole").output),wire::decode(record("point").output),{}});
    std::cout<<"PASS retained mixed demand and dimensions\n";
    uint64_t limit=UINT64_MAX;
    auto options=cugeo::geometry::cuda::test_support::options();options.owned_device_limit_state=&limit;
    options.owned_device_limit=[](void* state,uint64_t) {return *static_cast<uint64_t*>(state);};
    Fixture bounded(options);
    std::vector<uint8_t> pressure_states(65536,CUGEO_GEOMETRY_CUDA_NONEMPTY),pressure_dims(pressure_states.size(),CUGEO_GEOMETRY_CUDA_XY);
    auto valid=uploaded_points(bounded,pressure_states,pressure_dims);
    pressure_states[1]=CUGEO_GEOMETRY_CUDA_EMPTY;pressure_dims[1]=CUGEO_GEOMETRY_CUDA_XYZ;
    auto bad=uploaded_points(bounded,pressure_states,pressure_dims);
    const auto owned=cugeo::geometry::cuda::test_support::memory(bounded.owner).owned_device_bytes;
    limit=0;auto failure=derive(bounded,bad);expect(failure.status==CUGEO_GEOMETRY_CUDA_CAPACITY,"missing validation storage is a resource refusal");
    limit=UINT64_MAX;
    expect(cugeo::geometry::cuda::test_support::memory(bounded.owner).owned_device_bytes==owned,"resource refusal preserves input ownership");
    auto stats=descriptor<cugeo_geometry_cuda_stats>();
    {
        auto good=derive(bounded,valid,{},false,3857,&stats);check(good.status,bounded.diagnostic);
    }
    expect(stats.scratch_bytes>0 && cugeo::geometry::cuda::test_support::memory(bounded.owner).owned_device_bytes==owned,
           "probe releases output and measures validation storage");
    limit=owned+stats.scratch_bytes;
    failure=derive(bounded,bad);
    expect(failure.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(bounded.diagnostic.message,"row 1:"),
           "dimension refusal takes precedence when only validation storage fits");
    failure=derive(bounded,valid);
    expect(failure.status==CUGEO_GEOMETRY_CUDA_CAPACITY,"valid input still requires output storage");
    limit=UINT64_MAX;
    failure=derive(bounded,bad);expect(failure.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"admitted storage preserves dimension refusal");
}
void retained_points() {
    struct Budget {uint64_t limit=UINT64_MAX,peak=0;} budget;
    auto options=cugeo::geometry::cuda::test_support::options();options.owned_device_limit_state=&budget;
    options.owned_device_limit=[](void* state,uint64_t owned) {
        auto& b=*static_cast<Budget*>(state);b.peak=std::max(b.peak,owned);return b.limit;
    };
    Fixture f(options);
    const auto point=wire::decode(record("point").input),empty=wire::decode(record("point_empty").input);
    for (const size_t count:{31u,65537u}) {
        Rows rows(count,point),answers(count);
        rows[0]={};rows[7]=empty;
        rows[3]->rings[0][0]={0x8000000000000000ull,0x7fefffffffffffffull};
        rows[count-1]->rings[0][0]={1,0xbff0000000000000ull};
        auto xyz=*empty;xyz.axes=CUGEO_GEOMETRY_CUDA_XYZ;xyz.rings[0][0].push_back(0x7ff8000000000000ull);
        auto xyzm=*point;xyzm.axes=CUGEO_GEOMETRY_CUDA_XYZM;xyzm.rings[0][0].insert(xyzm.rings[0][0].end(),{0,0});
        rows[17]=xyz;rows[count-2]=xyzm;
        std::vector<uint8_t> selected(count,0);
        for (size_t i=0;i<count;++i) if (i%5!=1 || i==7) {
            selected[i]=1;answers[i]=wire::decode(record("point").output);
        }
        selected[17]=selected[count-2]=0;answers[17]=answers[count-2]={};
        selected[0]=1;answers[0]={};
        auto normalized=decode(f,rows,CUGEO_GEOMETRY_CUDA_POINT),retained=wkb_input(f,rows);
        const auto owned=cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes;
        budget.peak=owned;
        auto baseline=derive(f,normalized,selected);check(baseline.status,f.diagnostic);
        const auto publication_budget=budget.peak;
        compare(exported(f,baseline.output),answers);baseline.output.reset();
        if (count==65537)
            expect(publication_budget>owned,"large normalized publication establishes a nonzero allocation budget");
        budget.limit=publication_budget;
        auto stats=descriptor<cugeo_geometry_cuda_stats>();
        auto result=derive(f,retained,selected,count==31,3857,&stats);
        expect(result.status==CUGEO_GEOMETRY_CUDA_SUCCESS,"retained Point fits normalized publication budget: status "+
               std::to_string(result.status)+" "+f.diagnostic.message);
        if (count==31)
            expect(stats.kernel_launches==1 && stats.primitive_calls==0 &&
                   stats.scalar_reads==1 && stats.d2h_bytes==sizeof(uint64_t),
                   "small retained Point publication reads only its verdict");
        budget.limit=UINT64_MAX;
        compare(exported(f,result.output),answers);
        result.output.reset();
        expect(cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes==owned,
               "retained Point publication releases its independent storage");
        std::fill(selected.begin(),selected.end(),0);
        auto suppressed=derive(f,retained,selected);check(suppressed.status,f.diagnostic);
        const auto none=cugeo::geometry::cuda::info(f.owner,suppressed.output);
        expect(none.present_family_mask==0 && none.present_axes_mask==0,"no selected row: no present mask");
        compare(exported(f,suppressed.output),Rows(count));suppressed.output.reset();
        selected[17]=selected[count-2]=1;
        auto first=derive(f,retained,selected);
        expect(first.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,"row 17:"),
               "retained Point errors name the lowest demanded row");
        selected[17]=selected[count-2]=0;
        for (const auto row:{size_t(17),count-2}) {
            selected[row]=1;
            auto refused=derive(f,retained,selected);
            expect(refused.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && std::strstr(f.diagnostic.message,
                   ("row "+std::to_string(row)+":").c_str()),"retained Point lowest selected dimension error");
            if (count==65537) {
                budget.limit=owned+stats.scratch_bytes;
                refused=derive(f,retained,selected);
                expect(refused.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"selected dimension error precedes refused output allocation");
                selected[row]=0;
                auto capacity=derive(f,retained,selected);
                expect(capacity.status==CUGEO_GEOMETRY_CUDA_CAPACITY,"the measured validation-only budget refuses Point output");
            }
            budget.limit=UINT64_MAX;selected[row]=0;
        }
        if (count==31) {
            std::vector<uint64_t> map(count);for (size_t i=0;i<count;++i) map[i]=count-1-i;
            auto reordered=gather(f,{&retained},map);
            for (const int32_t srid:{0,4326,-17}) {
                auto relabeled=relabel(f,reordered,srid);
                selected[3]=1;Rows expected(count);expected[3]=wire::decode(record("point").output);
                expected[3]->srid=uint32_t(srid);
                auto result=derive(f,relabeled,selected,false,srid);check(result.status,f.diagnostic);
                relabeled.reset();
                compare(exported(f,result.output),expected);
            }
        }
        std::cout<<"PASS retained Point rows="<<count<<" publication room="<<publication_budget-owned
                 <<" launches="<<stats.kernel_launches<<" primitives="<<stats.primitive_calls
                 <<" d2h="<<stats.d2h_bytes<<'\n';
    }
}
void polygon_scale(Fixture& f) {
    const auto shell=*wire::decode(record("shell").input);
    auto polygon=shell,line=*wire::decode(record("shell").output);
    std::vector<std::vector<uint64_t>> ring;
    const auto bits=[](double value) {uint64_t out;std::memcpy(&out,&value,8);return out;};
    for (unsigned edge=0;edge<4;++edge) for (unsigned i=0;i<2048;++i) {
        const double u=i;
        const double x=edge==0 ? u : edge==1 ? 2048 : edge==2 ? 2048-u : 0;
        const double y=edge==0 ? 0 : edge==1 ? u : edge==2 ? 2048 : 2048-u;
        ring.push_back({bits(x),bits(y)});
    }
    ring.push_back(ring.front());polygon.rings={ring};line.rings={ring};
    auto stats=descriptor<cugeo_geometry_cuda_stats>();
    const auto large=decode(f,{polygon});auto result=derive(f,large,{},false,3857,&stats);check(result.status,f.diagnostic);
    compare(exported(f,result.output),{line});
    summary_matches(f,result.output,{line});
    std::cout<<"PROFILE dense polygon reads="<<stats.scalar_reads<<" d2h="<<stats.d2h_bytes<<'\n';
    Rows inputs(4097,wire::decode(record("hole").input)),answers(inputs.size(),wire::decode(record("hole").output));
    auto many=decode(f,inputs);result=derive(f,many,{},false,3857,&stats);check(result.status,f.diagnostic);
    compare(exported(f,result.output),answers);
    summary_matches(f,result.output,answers);
    std::cout<<"PROFILE polygon batch reads="<<stats.scalar_reads<<" d2h="<<stats.d2h_bytes<<'\n';
    std::cout<<"PASS polygon rows="<<inputs.size()<<" rings="<<inputs.size()*2<<" dense vertices="<<ring.size()<<'\n';
}
void logical_srids(Fixture& f) {
    const auto input=decode(f,{wire::decode(record("multi_empty").input),wire::decode(record("hole").input)});
    auto result=derive(f,input);check(result.status,f.diagnostic);
    for (int32_t srid:{0,4326,-17}) {
        auto relabeled=relabel(f,result.output,srid);
        expect(empty_collections(f,relabeled),"relabel retains certified collection storage fact");
        const Rows wanted{labeled(wire::decode(record("multi_empty").output),srid),
                          labeled(wire::decode(record("hole").output),srid)};
        compare(exported(f,relabeled),wanted);
        const auto source=decode(f,{wire::decode(record("hole").input)},CUGEO_GEOMETRY_CUDA_REGION,srid);
        auto boundary=derive(f,source,{},false,srid);check(boundary.status,f.diagnostic);
        compare(exported(f,boundary.output),{wanted[1]});
    }
    std::cout<<"PASS logical SRIDs and relabel facts\n";
}
// PER_VALUE: each output row keeps its input row's label (ST_Boundary keeps
// the SRID), through NULL extension, selection, duplicates and reordering.
void per_value_labels() {
    Fixture f;f.mode=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
    struct Case {const char* name;int32_t label;bool selected;};
    const auto run=[&](const std::vector<Case>& cases,bool wkb,bool points) {
        Rows inputs,wanted;std::vector<uint8_t> selected;
        for (const auto& c:cases) {
            const auto& r=record(c.name);
            inputs.push_back(labeled(wire::decode(r.input),c.label));
            wanted.push_back(c.selected ? labeled(wire::decode(r.output),c.label) : wire::Row{});
            selected.push_back(c.selected);
        }
        auto stored=wkb ? wkb_input(f,inputs) : decode(f,inputs);
        std::vector<uint64_t> order;Rows ordered;std::vector<uint8_t> chosen;
        for (uint64_t i=inputs.size();i-->0;) order.push_back(i);
        order.push_back(0);order.push_back(UINT64_MAX);
        for (auto i:order) {
            ordered.push_back(i==UINT64_MAX ? wire::Row{} : wanted[i]);chosen.push_back(i==UINT64_MAX || selected[i]);
        }
        const auto input=gather(f,{&stored},order);stored.reset();
        expect((cugeo::geometry::cuda::info(f.owner,input).kind==CUGEO_GEOMETRY_CUDA_WKB)==wkb,"labeled input storage");
        auto stats=descriptor<cugeo_geometry_cuda_stats>();
        auto result=derive(f,input,chosen,false,0,&stats);check(result.status,f.diagnostic);
        const auto metadata=cugeo::geometry::cuda::info(f.owner,result.output);
        expect((metadata.kind==CUGEO_GEOMETRY_CUDA_POINT)==points && metadata.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
               "labeled Boundary output storage and dimensions");
        compare(exported(f,result.output),ordered);
        summary_matches(f,result.output,ordered);
        if (points && wkb) {
            // geometry_boundary.h: labels add no decode, count, scan or readback to Point publication.
            expect(stats.kernel_launches==1 && stats.primitive_calls==0 && stats.scalar_reads==1 && stats.d2h_bytes==8,
                   "labeled retained Point publication reads only its verdict");
            std::cout<<"PASS labeled retained Point rows="<<order.size()<<" launches="<<stats.kernel_launches
                     <<" primitives="<<stats.primitive_calls<<" d2h="<<stats.d2h_bytes<<" d2d="<<stats.d2d_bytes<<'\n';
        }
        f.mode=CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
        const auto uniform=derive(f,input,chosen);
        f.mode=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        expect(uniform.status==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"a UNIFORM Boundary of labeled rows is a CRS mismatch");
    };
    for (bool wkb:{false,true}) {
        run({{"point",4326,true},{"null",0,true},{"point_empty",0,true},{"point",26918,false},{"point",3857,true}},
            wkb,true);
        run({{"hole",4326,true},{"multi_two",0,true},{"polygon_empty",32633,true},{"null",0,true},
             {"multi_empty",3857,true},{"shell",4269,false},{"multi_hole",999999,true}},wkb,false);
    }
    std::cout<<"PASS per-value Boundary labels normalized/WKB Point/region\n";
}
void lifetime() {
    Fixture f;
    const auto baseline=cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes;
    {
        auto input=decode(f,{wire::decode(record("hole").input)});
        auto result=derive(f,input);check(result.status,f.diagnostic);input.reset();
        Export exported(f,result.output);result.output.reset();
        compare(exported.rows(f),{wire::decode(record("hole").output)});
    }
    expect(cugeo::geometry::cuda::test_support::memory(f.owner).owned_device_bytes==baseline,"final release restores owned bytes");
    auto input=decode(f,{wire::decode(record("hole").input)});
    auto result=derive(f,input);check(result.status,f.diagnostic);
    Export exported(f,result.output);input.reset();result.output.reset();f.owner.reset();
    compare(exported.rows(f),{wire::decode(record("hole").output)});
    std::cout<<"PASS after-release export and memory accounting\n";
}
}
int main(int argc,char**) try {
    expect(argc==1,"unknown test argument");
    {Fixture f;corpus(f);empty_and_refused(f);collection_facts(f);logical_srids(f);point_demand(f);polygon_scale(f);}
    retained_points();per_value_labels();lifetime();
    return 0;
} catch (const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
