// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "tests/geometry/unary_union_rows.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "runtime_faults.hpp"
#include "../../examples/sample_data.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <thread>

namespace {
namespace s=cugeo::geometry::cuda;
namespace h=unary_union_rows;
using h::driver;
void expect(bool value,const std::string& why) { if (!value) throw std::runtime_error(why); }
uint64_t matrices=0, patterns=0;
struct Row { std::string id,left,right,matrix; int32_t srid; bool valid; std::array<std::string,4> matches; };
std::vector<Row> load(const std::string& path) {
    std::ifstream input(path); expect(bool(input),"missing stored relation capture");
    std::vector<Row> out; std::set<std::string> ids;
    for (std::string line;std::getline(input,line);) {
        std::stringstream stream(line); std::vector<std::string> fields;
        for (std::string field;std::getline(stream,field,'\t');) fields.push_back(field);
        expect(fields.size()==11,"invalid stored relation schema");
        Row r{fields[0],fields[2],fields[3],fields[4],int32_t(std::stoi(fields[1])),
            fields[5]!="false" && fields[6]!="false",{fields[7],fields[8],fields[9],fields[10]}};
        expect(ids.insert(r.id).second,"duplicate stored relation row");
        expect(r.matrix=="NULL" || (r.matrix.size()==9 && r.matrix.find_first_not_of("F012")==std::string::npos),"invalid stored cells");
        for (const auto& m:r.matches) expect(m=="true" || m=="false" || m=="NULL","invalid stored match");
        expect((r.matrix=="NULL")== (r.left=="NULL" || r.right=="NULL"),"stored NULL schema");
        out.push_back(std::move(r));
    }
    expect(!out.empty(),"empty relation capture"); return out;
}
struct Device {
    s::context context;
    CUcontext cuda=nullptr; CUstream producer=nullptr,consumer=nullptr; int32_t ordinal=-1;
    explicit Device(uint64_t rows=1<<21) {
        auto options=sample_options(); options.output_rows=rows;
        options.owned_device_bytes=1ull<<28;
        context=s::create_context(options);
        auto d=s::descriptor<cugeo_geometry_cuda_diagnostic>();
        s::check(cugeo_geometry_cuda_context_cuda_identity(context.get(),&cuda,&ordinal,&d),d);
        CUcontext primary=nullptr; driver(cuDevicePrimaryCtxRetain(&primary,ordinal),"retain context");
        driver(cuCtxPushCurrent(cuda),"push context");
        driver(cuStreamCreate(&producer,CU_STREAM_NON_BLOCKING),"producer");
        driver(cuStreamCreate(&consumer,CU_STREAM_NON_BLOCKING),"consumer");
    }
    ~Device() { cuStreamDestroy(producer); cuStreamDestroy(consumer); CUcontext prior=nullptr;cuCtxPopCurrent(&prior);cuDevicePrimaryCtxRelease(ordinal); }
    uint64_t used() { auto m=s::descriptor<cugeo_geometry_cuda_memory_info>();auto d=s::descriptor<cugeo_geometry_cuda_diagnostic>();s::check(cugeo_geometry_cuda_context_get_memory_info(context.get(),&m,&d),d);return m.owned_device_bytes; }
};
struct Maps {
    CUdeviceptr allocation=0; uint64_t* host=nullptr; uint64_t count;
    Maps(Device& d,const std::vector<uint64_t>& l,const std::vector<uint64_t>& r):count(l.size()) {
        expect(l.size()==r.size(),"map extent");
        driver(cuMemAlloc(&allocation,std::max<uint64_t>(16,count*16)),"map allocation");
        driver(cuMemAllocHost(reinterpret_cast<void**>(&host),std::max<uint64_t>(16,count*16)),"map staging");
        std::copy(l.begin(),l.end(),host);std::copy(r.begin(),r.end(),host+count);
        write(d);
    }
    void write(Device& d) { if(count) driver(cuMemcpyHtoDAsync(allocation,host,count*16,d.producer),"map upload"); }
    ~Maps(){cuMemFree(allocation);cuMemFreeHost(host);}
    cugeo_geometry_cuda_cuda_region_pair_selection_desc selection(Device& d) const {
        auto in=s::descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
        in.count=count;in.left_rows=reinterpret_cast<const uint64_t*>(allocation);
        in.right_rows=reinterpret_cast<const uint64_t*>(allocation+count*8);
        in.left_rows_bytes=in.right_rows_bytes=count*8;
        in.cuda_context=d.cuda;in.producer_stream=d.producer;return in;
    }
};
s::result run(Device& d,const s::geometry& l,const s::geometry& r,const Maps& maps,
              const cugeo_geometry_cuda_relate_request& request,cugeo_geometry_cuda_status wanted=CUGEO_GEOMETRY_CUDA_SUCCESS) {
    auto selection=maps.selection(d);auto diagnostic=s::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* raw=reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t(1));
    const auto status=cugeo_geometry_cuda_evaluate_selected_relate_device(d.context.get(),l.get(),r.get(),&request,&selection,&raw,nullptr,&diagnostic);
    expect(status==wanted,"relation status "+std::to_string(status)+" expected "+std::to_string(wanted)+" "+diagnostic.message);
    expect(status ? raw==nullptr : raw!=nullptr,"failure atomic result");return s::result(raw);
}
void compare(cugeo_geometry_cuda_result* result,const std::vector<const Row*>& rows,const std::vector<uint64_t>& order,
             int mask=-1,const std::string& negative={}) {
    auto d=s::descriptor<cugeo_geometry_cuda_diagnostic>();auto info=s::descriptor<cugeo_geometry_cuda_result_info>();
    s::check(cugeo_geometry_cuda_result_get_info(result,&info,&d),d);
    expect(info.length==order.size(),"selected relation row count");
    std::vector<uint8_t> values(order.size()*(mask<0 ? 9 : 1)),valid(order.size());
    s::check(mask<0 ? cugeo_geometry_cuda_result_copy_relations_host(result,values.data(),valid.data(),order.size(),&d)
                    : cugeo_geometry_cuda_result_copy_booleans_host(result,values.data(),valid.data(),order.size(),&d),d);
    for(size_t i=0;i<order.size();++i) {
        const Row* row=order[i]==UINT64_MAX ? nullptr : rows.at(order[i]);
        const bool present=row && row->matrix!="NULL";
        expect(bool(valid[i])==present,"selected relation NULL");
        if(!present)continue;
        if(mask<0) {
            std::string expected=row->matrix;
            if(negative=="cell" && matrices==0)expected[8]='F';
            if(negative=="row" && matrices==0)expected=expected=="0FFFFFFF2" ? "FF0FFF0F2" : "0FFFFFFF2";
            expect(std::string(reinterpret_cast<char*>(values.data()+9*i),9)==expected,row->id+" stored matrix cells");++matrices;
        } else {expect(bool(values[i])==(row->matches[mask]=="true"),row->id+" stored pattern");++patterns;}
    }
}
void corpus(Device& d,const std::vector<Row>& rows,const std::string& negative) {
    std::map<int32_t,std::vector<const Row*>> groups;
    for(const auto& row:rows)groups[row.srid].push_back(&row);
    const auto baseline=d.used();
    for(auto assurance:{CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID})
    for(const auto& [srid,all]:groups) {
        std::vector<const Row*> selected;
        for(auto* row:all)if(assurance!=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID || row->valid)selected.push_back(row);
        std::vector<std::string> left,right;std::vector<uint64_t> order;
        for(auto* row:selected){left.push_back(row->left);right.push_back(row->right);}
        if(left.empty())continue;
        auto l=h::decode(d.context,left,srid,CUGEO_GEOMETRY_CUDA_ANY,1201,assurance);
        auto r=h::decode(d.context,right,srid,CUGEO_GEOMETRY_CUDA_ANY,1202,assurance);
        for(uint64_t i=selected.size();i>0;--i)order.push_back(i-1);
        order.insert(order.end(),{0,0,UINT64_MAX});
        auto right_order=order; right_order.back()=0;
        Maps maps(d,order,right_order);
        auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
        auto out=run(d,l,r,maps,request);compare(out.get(),selected,order,-1,negative);
        for(unsigned p=0;p<4;++p) {
            static const char* masks[]={"T********","FF*FF****","F***T****","T*F**FFF*"};
            request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;
            for(unsigned j=0;j<9;++j)request.requirements[j]=masks[p][j]=='T' ? 14 : masks[p][j]=='F' ? 1 : 15;
            auto match=run(d,l,r,maps,request);compare(match.get(),selected,order,p);
        }
        std::fill(std::begin(request.requirements),std::end(request.requirements),15);
        request.requirements[7]=4;
        auto dimension=run(d,l,r,maps,request);
        std::vector<uint8_t> bits(order.size()),valid(order.size());auto match_diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();
        s::check(cugeo_geometry_cuda_result_copy_booleans_host(dimension.get(),bits.data(),valid.data(),order.size(),&match_diag),match_diag);
        for(size_t i=0;i<order.size();++i) {
            const bool present=order[i]!=UINT64_MAX && selected.at(order[i])->matrix!="NULL";
            expect(bool(valid[i])==present,"dimension match NULL");
            if(present)expect(bool(bits[i])==(selected.at(order[i])->matrix[7]=='1'),"exact boundary dimension match");
        }
        request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;std::fill(std::begin(request.requirements),std::end(request.requirements),0);
        std::vector<uint64_t> empty;Maps zero(d,empty,empty);
        auto z=run(d,l,r,zero,request);expect(s::info(z).length==0,"owned zero relation result");
        ArrowSchema schema{};ArrowDeviceArray array{};auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();
        s::check(cugeo_geometry_cuda_result_export_relate_arrow_device(out.get(),d.consumer,&schema,&array,&diag),diag);
        expect(std::string(schema.format)=="w:9" && array.array.length==int64_t(order.size()) && array.array.n_buffers==2,"Arrow fixed binary contract");
        std::vector<uint8_t> packed((order.size()+7)/8),cells(order.size()*9);
        driver(cuMemcpyDtoHAsync(packed.data(),reinterpret_cast<CUdeviceptr>(array.array.buffers[0]),packed.size(),d.consumer),"Arrow validity read");
        driver(cuMemcpyDtoHAsync(cells.data(),reinterpret_cast<CUdeviceptr>(array.array.buffers[1]),cells.size(),d.consumer),"Arrow cells read");
        driver(cuStreamSynchronize(d.consumer),"Arrow completion");
        for(size_t i=0;i<order.size();++i) {
            const bool present=order[i]!=UINT64_MAX && selected.at(order[i])->matrix!="NULL";
            expect(bool(packed[i/8]&(1u<<(i%8)))==present,"Arrow validity");
            if(present)expect(std::string(reinterpret_cast<char*>(cells.data()+i*9),9)==selected.at(order[i])->matrix,"Arrow cells");
        }
        cugeo_geometry_cuda_cuda_result_view view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);cugeo_geometry_cuda_device_lease* lease=nullptr;
        s::check(cugeo_geometry_cuda_result_borrow_device(out.get(),d.consumer,&view,&lease,&diag),diag);
        l.reset();r.reset();out.reset();schema.release(&schema);
        driver(cuMemcpyDtoHAsync(cells.data(),reinterpret_cast<CUdeviceptr>(view.values),cells.size(),d.consumer),"retained cells");
        s::check(cugeo_geometry_cuda_device_lease_release(lease,&diag),diag);
        array.array.release(&array.array);
        for(size_t i=0;i<order.size();++i)if(order[i]!=UINT64_MAX && selected.at(order[i])->matrix!="NULL")
            expect(std::string(reinterpret_cast<char*>(cells.data()+i*9),9)==selected.at(order[i])->matrix,"lease after parent release");
    }
    expect(d.used()==baseline,"relation corpus releases device accounting");
}
void point_pairs(Device& d,const std::vector<Row>& rows) {
    for(const char* id:{"point_same_x","point_same_x_reverse","point_signed_zero","point_signed_zero_reverse"}) {
        auto it=std::find_if(rows.begin(),rows.end(),[&](const Row& row){return row.id==id;});
        expect(it!=rows.end(),std::string(id)+" stored witness present");
        auto l=h::decode(d.context,{it->left},it->srid,CUGEO_GEOMETRY_CUDA_POINT);
        auto r=h::decode(d.context,{it->right},it->srid,CUGEO_GEOMETRY_CUDA_POINT);
        if(it->id.find("signed_zero")!=std::string::npos) {
            std::array<uint64_t,2> x{};unsigned operand=0;
            for(auto* geometry:{l.get(),r.get()}) {
                auto view=s::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();
                cugeo_geometry_cuda_device_lease* lease=nullptr;
                s::check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry,d.consumer,&view,&lease,&diag),diag);
                driver(cuMemcpyDtoHAsync(&x[operand++],reinterpret_cast<CUdeviceptr>(view.geometry.coordinates),8,d.consumer),"signed-zero X read");
                s::check(cugeo_geometry_cuda_device_lease_release(lease,&diag),diag);
            }
            const bool reverse=it->id=="point_signed_zero_reverse";
            expect(x[reverse ? 1 : 0]==0 && x[reverse ? 0 : 1]==(uint64_t(1)<<63),it->id+" distinct signed-zero device bits");
        }
        Maps maps(d,{0},{0});auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
        auto out=run(d,l,r,maps,request);compare(out.get(),{&*it},{0});
    }
}
void controls(Device& d,const std::vector<Row>& rows) {
    const auto& point=*std::find_if(rows.begin(),rows.end(),[](const Row& r){return r.id=="point_equal";});
    auto p=h::decode(d.context,{point.left,"NULL"},point.srid,CUGEO_GEOMETRY_CUDA_POINT,1221,CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING);
    auto q=h::decode(d.context,{point.right},point.srid,CUGEO_GEOMETRY_CUDA_POINT,1222,CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID);
    auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
    Maps map(d,{0},{0});
    auto result=run(d,p,q,map,request);
    request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;std::fill(std::begin(request.requirements),std::end(request.requirements),15);
    const std::string matrix="0FFFFFFF2";
    for(unsigned cell=0;cell<9;++cell)for(unsigned mask=0;mask<16;++mask) {
        request.requirements[cell]=uint8_t(mask);auto out=run(d,p,q,map,request);
        uint8_t value=0,valid=0;auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();
        s::check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),&value,&valid,1,&diag),diag);
        const std::string alphabet="F012";const auto index=alphabet.find(matrix[cell]);
        expect(valid && bool(value)==bool(mask&(1u<<index)),"canonical allowed-cell set");request.requirements[cell]=15;
    }
    request.requirements[0]=16;run(d,p,q,map,request,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    request.requirements[0]=15;
    auto foreign=h::decode(d.context,{"0101000000000000000000f03f000000000000f03f"},3857,CUGEO_GEOMETRY_CUDA_POINT,1223);
    run(d,p,foreign,map,request,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
    Maps null(d,{1},{0});run(d,p,foreign,null,request);
    Maps missing(d,{UINT64_MAX},{0});run(d,p,foreign,missing,request);
    Maps bad(d,{UINT64_MAX},{1});run(d,p,q,bad,request,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;std::fill(std::begin(request.requirements),std::end(request.requirements),0);
    auto selection=map.selection(d);selection.left_rows_bytes=0;
    auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* raw=nullptr;
    expect(cugeo_geometry_cuda_evaluate_selected_relate_device(d.context.get(),p.get(),q.get(),&request,&selection,&raw,nullptr,&diag)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw,"map span rejection");
    selection=map.selection(d);selection.device_ordinal=1;
    expect(cugeo_geometry_cuda_evaluate_selected_relate_device(d.context.get(),p.get(),q.get(),&request,&selection,&raw,nullptr,&diag)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !raw,"map device rejection");
    Device other;selection=map.selection(d);
    expect(cugeo_geometry_cuda_evaluate_selected_relate_device(other.context.get(),p.get(),q.get(),&request,&selection,&raw,nullptr,&diag)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !raw,"handle owner rejection");
    request.reserved[0]=1;run(d,p,q,map,request,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);request.reserved[0]=0;
    auto empty=h::decode(d.context,{"0101000000000000000000f87f000000000000f87f"},3857,CUGEO_GEOMETRY_CUDA_POINT,1224);
    run(d,p,empty,map,request,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
    auto area_row=std::find_if(rows.begin(),rows.end(),[](const Row& r){return r.id=="numeric_inside";});expect(area_row!=rows.end(),"numeric capture present");
    auto area=h::decode(d.context,{area_row->right},point.srid,CUGEO_GEOMETRY_CUDA_REGION,1225,CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING);
    run(d,area,area,map,request,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    const std::vector<uint64_t> repeated(uint64_t(1)<<21,0);
    Maps many(d,repeated,repeated);
    auto batch=run(d,p,q,many,request);
    std::vector<uint8_t> cells(repeated.size()*9),validity(repeated.size());
    auto batch_diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();
    s::check(cugeo_geometry_cuda_result_copy_relations_host(batch.get(),cells.data(),validity.data(),repeated.size(),&batch_diag),batch_diag);
    expect(s::info(batch).length==repeated.size(),"large selected occurrence extent");
    for(size_t i=0;i<repeated.size();++i)
        expect(validity[i] && std::equal(point.matrix.begin(),point.matrix.end(),cells.begin()+i*9),"large selected occurrence cells");
    // The result budget protects the selected occurrence count, including repeats.
    Device tight(1);auto tp=h::decode(tight.context,{point.left},point.srid,CUGEO_GEOMETRY_CUDA_POINT);
    Maps twice(tight,{0,0},{0,0});run(tight,tp,tp,twice,request,CUGEO_GEOMETRY_CUDA_CAPACITY);
    sample_data data{};sample_initialize(&data);
    data.point_desc.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    data.point_dimensions[0]=CUGEO_GEOMETRY_CUDA_XYZ;
    auto axes=s::upload(d.context,data.point_desc);
    run(d,axes,p,map,request,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    Maps suppressed(d,{0},{1});run(d,axes,p,suppressed,request);
    data.point_dimensions[0]=CUGEO_GEOMETRY_CUDA_XY;data.points[0]=INFINITY;
    auto nonfinite=s::upload(d.context,data.point_desc);
    run(d,nonfinite,p,map,request,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    run(d,nonfinite,p,suppressed,request);
    Maps delayed(d,{UINT64_MAX},{UINT64_MAX});
    driver(cuStreamSynchronize(d.producer),"initialize delayed maps");
    cugeo::geometry::cuda::test_support::StreamGate gate(reinterpret_cast<cudaStream_t>(d.producer));
    delayed.host[0]=0;delayed.host[1]=0;delayed.write(d);
    std::thread opener([&]{gate.wait_entered();std::this_thread::sleep_for(std::chrono::milliseconds(100));gate.open();});
    auto produced=run(d,p,q,delayed,request);opener.join();
    expect(!gate.expired(),"producer ordering gate expired");
    compare(produced.get(),{&point},{0});
}
void batch_errors(Device& d,const std::vector<Row>& rows) {
    const auto& point=*std::find_if(rows.begin(),rows.end(),[](const Row& r){return r.id=="point_equal";});
    auto p=h::decode(d.context,{point.left},point.srid,CUGEO_GEOMETRY_CUDA_POINT);
    auto check_map=[&](const s::geometry& l,const s::geometry& r,const std::vector<uint64_t>& ls,
                       const std::vector<uint64_t>& rs,uint64_t occurrence,const char* side) {
        Maps maps(d,ls,rs);auto selection=maps.selection(d);auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();
        request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* out=nullptr;
        const auto status=cugeo_geometry_cuda_evaluate_selected_relate_device(d.context.get(),l.get(),r.get(),&request,&selection,&out,nullptr,&diag);
        expect(status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !out,"batch range error priority/publication");
        expect(std::string(diag.message)=="occurrence "+std::to_string(occurrence)+" names a "+side+" row outside the geometry extent","earliest range occurrence/side diagnostic");
    };
    check_map(p,p,{0,UINT64_MAX,7,8},{0,8,7,UINT64_MAX},1,"right");
    check_map(p,p,{0,8,UINT64_MAX},{0,8,8},1,"left");
    check_map(p,p,{UINT64_MAX,9},{9,UINT64_MAX},0,"right");
    check_map(p,p,{9,UINT64_MAX},{UINT64_MAX,9},0,"left");
    check_map(p,p,{UINT64_MAX-1,UINT64_MAX},{UINT64_MAX,UINT64_MAX-1},0,"left");
    auto no_rows=h::decode(d.context,{},point.srid,CUGEO_GEOMETRY_CUDA_POINT);
    check_map(no_rows,p,{0,UINT64_MAX},{UINT64_MAX,0},0,"left");
    Maps absent(d,{UINT64_MAX,UINT64_MAX},{0,UINT64_MAX});
    auto absent_request=s::descriptor<cugeo_geometry_cuda_relate_request>();absent_request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
    auto absent_result=run(d,no_rows,p,absent,absent_request);uint8_t absent_cells[18]{},absent_valid[2]={1,1};
    auto absent_diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();
    s::check(cugeo_geometry_cuda_result_copy_relations_host(absent_result.get(),absent_cells,absent_valid,2,&absent_diag),absent_diag);
    expect(s::info(absent_result).length==2 && !absent_valid[0] && !absent_valid[1],"missing selections over zero-row storage preserve NULL occurrences");
    auto area_row=std::find_if(rows.begin(),rows.end(),[](const Row& r){return r.id=="numeric_inside";});
    auto area=h::decode(d.context,{area_row->right},point.srid,CUGEO_GEOMETRY_CUDA_REGION);
    check_map(area,area,{0,0,9},{0,9,0},1,"right");
    auto foreign=h::decode(d.context,{"0101000000000000000000f03f000000000000f03f"},3857,CUGEO_GEOMETRY_CUDA_POINT);
    check_map(p,foreign,{0,0,0},{0,0,9},2,"right");
    sample_data data{};sample_initialize(&data);data.point_dimensions[0]=CUGEO_GEOMETRY_CUDA_XYZ;
    data.point_desc.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    auto mixed=s::upload(d.context,data.point_desc);
    auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
    Maps unsupported_first(d,{0,1},{0,0});run(d,mixed,foreign,unsupported_first,request,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    Maps crs_first(d,{1,0},{0,0});run(d,mixed,foreign,crs_first,request,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
    data.point_dimensions[0]=CUGEO_GEOMETRY_CUDA_XY;data.points[0]=INFINITY;auto nonfinite=s::upload(d.context,data.point_desc);
    Maps one(d,{0},{0});run(d,nonfinite,foreign,one,request,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
    auto line=h::decode(d.context,{"01020000000200000000000000000000000000000000000000000000000000f03f000000000000f03f"},3857,CUGEO_GEOMETRY_CUDA_REGION);
    run(d,p,line,one,request,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
    Device tight(1);auto tp=h::decode(tight.context,{point.left},point.srid,CUGEO_GEOMETRY_CUDA_POINT);
    Maps bad_budget(tight,{0,9},{0,0});auto selection=bad_budget.selection(tight);auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* out=nullptr;
    expect(cugeo_geometry_cuda_evaluate_selected_relate_device(tight.context.get(),tp.get(),tp.get(),&request,&selection,&out,nullptr,&diag)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !out,"map error precedes result allocation refusal");
}
void submission_failures(Device& d,const std::vector<Row>& rows) {
    const auto& point=*std::find_if(rows.begin(),rows.end(),[](const Row& r){return r.id=="point_equal";});
    auto p=h::decode(d.context,{point.left},point.srid,CUGEO_GEOMETRY_CUDA_POINT);
    Maps map(d,{0},{0});auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
    auto faults=cugeo::geometry::cuda::test::load_runtime_faults();
    for(auto api:{cugeo::geometry::cuda::test::kMemsetAsync,cugeo::geometry::cuda::test::kMemcpyAsync,cugeo::geometry::cuda::test::kGetDevice,cugeo::geometry::cuda::test::kDeviceGetAttribute})
    for(auto error:{cudaErrorMemoryAllocation,cudaErrorUnknown}) {
        const auto used=d.used();faults.reset();faults.arm(api,1,error);
        run(d,p,p,map,request,error==cudaErrorMemoryAllocation ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
        expect(faults.fired(),"selected relation submission fault not reached");faults.disarm();
        expect(d.used()==used,"failed relation submission leaked accounting");
        auto recovered=run(d,p,p,map,request);compare(recovered.get(),{&point},{0});
    }
}
void context_lifetime(const std::vector<Row>& rows) {
    Device d;
    const auto& point=*std::find_if(rows.begin(),rows.end(),[](const Row& r){return r.id=="point_equal";});
    auto p=h::decode(d.context,{point.left},point.srid,CUGEO_GEOMETRY_CUDA_POINT);
    Maps map(d,{0},{0});auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
    auto out=run(d,p,p,map,request);auto diag=s::descriptor<cugeo_geometry_cuda_diagnostic>();
    ArrowSchema schema{};ArrowDeviceArray array{};
    s::check(cugeo_geometry_cuda_result_export_relate_arrow_device(out.get(),d.consumer,&schema,&array,&diag),diag);
    cugeo_geometry_cuda_cuda_result_view view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);cugeo_geometry_cuda_device_lease* lease=nullptr;
    s::check(cugeo_geometry_cuda_result_borrow_device(out.get(),d.consumer,&view,&lease,&diag),diag);
    p.reset();out.reset();d.context.reset();
    std::array<char,9> cells{};
    driver(cuMemcpyDtoHAsync(cells.data(),reinterpret_cast<CUdeviceptr>(view.values),9,d.consumer),"context retained read");
    s::check(cugeo_geometry_cuda_device_lease_release(lease,&diag),diag);
    expect(std::string(cells.data(),9)==point.matrix,"lease retains released context");
    driver(cuMemcpyDtoHAsync(cells.data(),reinterpret_cast<CUdeviceptr>(array.array.buffers[1]),9,d.consumer),"Arrow retained read");
    driver(cuStreamSynchronize(d.consumer),"Arrow retained completion");
    expect(std::string(cells.data(),9)==point.matrix,"Arrow retains released context");
    array.array.release(&array.array);schema.release(&schema);

}
}
void selected_relate_contract(uint32_t left_kind,uint32_t right_kind,uint32_t result_kind) {
#ifdef CUGEO_GEOMETRY_CUDA_RELATE_FIXTURE
    const auto rows=load(CUGEO_GEOMETRY_CUDA_RELATE_FIXTURE); Device device;
    const auto id=left_kind==CUGEO_GEOMETRY_CUDA_POINT && right_kind==CUGEO_GEOMETRY_CUDA_POINT ? "point_equal" :
                  left_kind==CUGEO_GEOMETRY_CUDA_REGION && right_kind==CUGEO_GEOMETRY_CUDA_POINT ? "numeric_inside_reverse" : "numeric_inside";
    auto it=std::find_if(rows.begin(),rows.end(),[&](const Row& row){return row.id==id;});
    expect(it!=rows.end(),"capability stored witness");
    std::vector<std::string> ls{it->left},rs{it->right};
    if(left_kind==CUGEO_GEOMETRY_CUDA_REGION && right_kind==CUGEO_GEOMETRY_CUDA_REGION) {
        ls.push_back(it->right); rs.push_back(it->left);
    }
    auto l=h::decode(device.context,ls,it->srid,CUGEO_GEOMETRY_CUDA_ANY,1291,CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING);
    auto r=h::decode(device.context,rs,it->srid,CUGEO_GEOMETRY_CUDA_ANY,1292,CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING);
    expect(s::info(device.context,l).kind==left_kind && s::info(device.context,r).kind==right_kind,"advertised storage tuple");
    Maps maps(device,{0},{0});
    auto request=s::descriptor<cugeo_geometry_cuda_relate_request>();request.result_kind=result_kind;
    if(result_kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS) {
        std::fill(std::begin(request.requirements),std::end(request.requirements),15); request.requirements[0]=14;
    }
    auto out=run(device,l,r,maps,request);
    compare(out.get(),{&*it},{0},result_kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS ? -1 : 0);
#else
    (void)left_kind;(void)right_kind;(void)result_kind;
#endif
}
#ifndef CUGEO_GEOMETRY_CUDA_SELECTED_RELATE_NO_MAIN
int main(int argc,char** argv) {try {
    expect(argc>=2 && argc<=3,"usage: selected_relate rows.tsv [cell|row|faults]");
    expect(argc<3 || std::string(argv[2])=="cell" || std::string(argv[2])=="row" || std::string(argv[2])=="faults","unknown negative control");
    const auto rows=load(argv[1]);Device device;
    if(argc==3 && std::string(argv[2])=="faults") {submission_failures(device,rows);std::cout<<"selected relation submission failures PASS\n";return 0;}
    corpus(device,rows,argc==3 ? argv[2] : "");point_pairs(device,rows);controls(device,rows);batch_errors(device,rows);context_lifetime(rows);
    std::cout<<"stored matrices="<<matrices<<" patterns="<<patterns<<" PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

#endif
