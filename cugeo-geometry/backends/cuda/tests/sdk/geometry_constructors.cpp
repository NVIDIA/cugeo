// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using cugeo::geometry::cuda::test_support::Device;
struct Row { std::array<uint64_t,4> bits;unsigned valid;bool selected;uint8_t state;const char* wire; };
struct DistanceCase { const char* name;std::array<uint64_t,4> bits;bool failed;uint64_t result;const char* message; };
struct Captured { const char* name;cugeo_geometry_cuda_geometry_constructor operation;std::array<bool,4> scalar;std::vector<Row> rows; };
#include "../geometry/fixtures/constructor-rows.hpp"
size_t observations=0;
void expect(bool value,const std::string& why) { if (!value) throw std::runtime_error(why); }
void cuda(cudaError_t code) { if (code) throw std::runtime_error(cudaGetErrorString(code)); }
void check(cugeo_geometry_cuda_status code,cugeo_geometry_cuda_diagnostic& d) { cugeo::geometry::cuda::check(code,d); }
struct Stream {
    cudaStream_t value{};
    Stream() { cuda(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    operator CUstream() const { return reinterpret_cast<CUstream>(value); }
};
template<class T> void upload(Device& device,const std::vector<T>& host,Stream& stream) {
    if (!host.empty()) cuda(cudaMemcpyAsync(device.pointer,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice,stream.value));
}
template<class T> std::vector<T> read(const T* pointer,size_t n,Stream& stream) {
    std::vector<T> values(n);
    if (n) cuda(cudaMemcpyAsync(values.data(),pointer,n*sizeof(T),cudaMemcpyDeviceToHost,stream.value));
    cuda(cudaStreamSynchronize(stream.value));return values;
}
std::vector<uint8_t> unhex(const char* hex) {
    std::vector<uint8_t> bytes;
    if (hex) for (size_t i=0;hex[i];i+=2) bytes.push_back(uint8_t(std::stoul(std::string(hex+i,2),nullptr,16)));
    return bytes;
}
cugeo::geometry::cuda::geometry construct(cugeo_geometry_cuda_context* context,Stream& stream,const Captured& capture,unsigned mask_kind,bool late=false) {
    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
    request.identity.lo=1;request.operation=capture.operation;request.rows=capture.rows.size();request.producer_stream=stream;
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_cuda_identity(context,&request.cuda_context,&request.device_ordinal,&d),d);
    std::vector<Device> inputs,masks;
    std::array<std::vector<uint64_t>,4> values;
    std::array<std::vector<uint8_t>,4> validity;
    std::vector<uint8_t> selected;
    for (const auto& row:capture.rows) selected.push_back(row.selected);
    Device demand(selected.size());upload(demand,selected,stream);
    request.selected=selected.empty() ? nullptr : static_cast<uint8_t*>(demand.pointer);
    request.selected_bytes=selected.size();
    const int active=capture.operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ? 2 : 4;
    for (int a=0;a<active;++a) {
        const auto count=capture.scalar[a] ? size_t{1} : capture.rows.size();
        auto& column=request.ordinates[a];column=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
        column.length=count;column.values_bytes=count*8;
        for (size_t i=0;i<count;++i) values[a].push_back(capture.rows[i].bits[a]);
        inputs.emplace_back(count*8);upload(inputs.back(),values[a],stream);
        column.values=static_cast<double*>(inputs.back().pointer);
        if (mask_kind==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP) {
            column.validity_bit_offset=3;validity[a].assign((count+3+7)/8,0);
            for (size_t i=0;i<count;++i) if (capture.rows[i].valid&(1u<<a)) validity[a][(i+3)/8]|=1u<<((i+3)%8);
        } else {
            for (size_t i=0;i<count;++i) validity[a].push_back(bool(capture.rows[i].valid&(1u<<a)));
        }
        masks.emplace_back(validity[a].size());upload(masks.back(),validity[a],stream);
        column.validity_encoding=mask_kind;column.validity=static_cast<uint8_t*>(masks.back().pointer);
        column.validity_bytes=validity[a].size();
    }
    // Host upload sources remain live until their producer work has completed.
    cuda(cudaStreamSynchronize(stream.value));
    cugeo_geometry_cuda_geometry* raw=nullptr;
    if (late) {
        uint64_t* pinned=nullptr;
        cuda(cudaMallocHost(reinterpret_cast<void**>(&pinned),values[0].size()*8));
        std::memcpy(pinned,values[0].data(),values[0].size()*8);
        cuda(cudaMemsetAsync(inputs[0].pointer,0,values[0].size()*8,stream.value));
        cuda(cudaStreamSynchronize(stream.value));
        cugeo::geometry::cuda::test_support::StreamGate gate(stream.value);
        cuda(cudaMemcpyAsync(inputs[0].pointer,pinned,values[0].size()*8,cudaMemcpyHostToDevice,stream.value));
        expect(gate.wait_entered(),"producer gate entered");
        auto pending=std::async(std::launch::async,[&] { return cugeo_geometry_cuda_geometry_construct_device(context,&request,&raw,nullptr,&d); });
        const auto state=pending.wait_for(std::chrono::milliseconds(50));
        gate.open();
        const auto status=pending.get();
        cuda(cudaFreeHost(pinned));
        expect(state==std::future_status::timeout && !gate.expired(),"constructor waits for late producer input");
        check(status,d);
    } else check(cugeo_geometry_cuda_geometry_construct_device(context,&request,&raw,nullptr,&d),d);
    return cugeo::geometry::cuda::geometry(raw);
}
// A fill of copies of the borrowed spans validates every record and requires
// the published inventory and root masks; a constructor adopts its records
// without that walk, so this is its independent check.
void refill(cugeo_geometry_cuda_context* context,const cugeo_geometry_cuda_cuda_geometry_desc& view,Stream& stream,const std::string& name) {
    struct Spans { const cugeo_geometry_cuda_geometry_desc* from;cudaStream_t stream; };
    const auto fill=[](void* state,const cugeo_geometry_cuda_cuda_geometry_desc* storage) -> int {
        const auto& from=*static_cast<Spans*>(state)->from;const auto& to=storage->geometry;
        const auto s=static_cast<Spans*>(state)->stream;
        const std::array<std::array<const void*,2>,6> spans{{{to.wkb_offsets,from.wkb_offsets},{to.wkb_payload,from.wkb_payload},
            {to.states,from.states},{to.dimensions,from.dimensions},{to.families,from.families},{to.wkb_nan_points,from.wkb_nan_points}}};
        const std::array<uint64_t,6> bytes{from.wkb_offsets_bytes,from.wkb_payload_bytes,from.states_bytes,
            from.dimensions_bytes,from.families_bytes,from.wkb_nan_points_bytes};
        for (size_t i=0;i<spans.size();++i)
            if (bytes[i] && cudaMemcpyAsync(const_cast<void*>(spans[i][0]),spans[i][1],bytes[i],cudaMemcpyDeviceToDevice,s))
                return 1;
        return 0;
    };
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    for (bool wrong:{false,true}) {
        auto shape=view;auto& g=shape.geometry;
        g.wkb_offsets=nullptr;g.wkb_payload=nullptr;g.states=nullptr;g.dimensions=nullptr;g.families=nullptr;g.wkb_nan_points=nullptr;
        shape.producer_stream=stream;g.vertices+=wrong;
        Spans spans{&view.geometry,stream.value};cugeo_geometry_cuda_geometry* raw=nullptr;
        const auto status=cugeo_geometry_cuda_geometry_fill_device(context,&shape,fill,&spans,&raw,nullptr,&d);
        cugeo::geometry::cuda::geometry kept(raw);
        expect(wrong ? status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !raw : status==CUGEO_GEOMETRY_CUDA_SUCCESS && raw,
            name+(wrong ? ": refill refuses a differing inventory" : ": refill validates the published inventory"));
    }
}
void compare(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* geometry,Stream& stream,const std::vector<Row>& rows,const std::string& name) {
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto info=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(context,geometry,&info,&d),d);
    expect(info.kind==CUGEO_GEOMETRY_CUDA_WKB && info.rows==rows.size() && info.identity.lo==1,name+": public geometry info");
    auto view=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease=nullptr;
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry,stream,&view,&lease,&d),d);
    expect(view.geometry.kind==CUGEO_GEOMETRY_CUDA_WKB && view.geometry.rows==rows.size(),name+": owned WKB rows");
    const auto offsets=read(view.geometry.wkb_offsets,rows.size()+1,stream);
    const auto payload=read(view.geometry.wkb_payload,view.geometry.wkb_payload_bytes,stream);
    const auto states=read(view.geometry.states,rows.size(),stream);
    for (size_t i=0;i<rows.size();++i) {
        expect(states[i]==rows[i].state,name+": logical state row "+std::to_string(i));
        if (!states[i]) continue;
        const auto expected=unhex(rows[i].wire);
        expect(std::vector<uint8_t>(payload.begin()+offsets[i],payload.begin()+offsets[i+1])==expected,
            name+": captured full WKB/ordinate/ring association row "+std::to_string(i));
        ++observations;
    }
    refill(context,view,stream,name);
    check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);
    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
    request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;request.row_count=rows.size();
    ArrowSchema schema{};ArrowDeviceArray array{};
    check(cugeo_geometry_cuda_geometry_export_arrow_device(context,geometry,&request,&schema,&array,nullptr,nullptr,&d),d);
    const auto wire_offsets=read(static_cast<const int64_t*>(array.array.buffers[1]),rows.size()+1,stream);
    const auto wire=read(static_cast<const uint8_t*>(array.array.buffers[2]),wire_offsets.back(),stream);
    for (size_t i=0;i<rows.size();++i) if (rows[i].state) {
        expect(std::vector<uint8_t>(wire.begin()+wire_offsets[i],wire.begin()+wire_offsets[i+1])==unhex(rows[i].wire),name+": ordinary ISO WKB");
    }
    array.array.release(&array.array);schema.release(&schema);
}
void gather(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* geometry,Stream& stream,const Captured& capture) {
    std::vector<uint64_t> map;
    std::vector<Row> wanted;
    for (size_t i=capture.rows.size();i--;) {
        map.push_back(i);map.push_back(i);wanted.push_back(capture.rows[i]);wanted.push_back(capture.rows[i]);
    }
    map.push_back(UINT64_MAX);wanted.push_back({{},0,false,CUGEO_GEOMETRY_CUDA_NULL,nullptr});
    Device rows(map.size()*8);upload(rows,map,stream);cuda(cudaStreamSynchronize(stream.value));
    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    request.identity.lo=1;
    request.count=map.size();request.rows=static_cast<uint64_t*>(rows.pointer);request.rows_bytes=map.size()*8;
    request.producer_stream=stream;
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_cuda_identity(context,&request.cuda_context,&request.device_ordinal,&d),d);
    cugeo_geometry_cuda_geometry* result=nullptr;
    check(cugeo_geometry_cuda_geometry_gather_device(context,&geometry,1,&request,&result,nullptr,&d),d);
    cugeo::geometry::cuda::geometry kept(result);compare(context,result,stream,wanted,capture.name);
}
size_t multi_block(cugeo_geometry_cuda_context* context,Stream& stream) {
    size_t cases=0;
    for (auto operation:{CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT,CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE}) {
        Captured capture{operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ? "multi-block Point" : "multi-block Envelope",operation,{}, {}};
        std::vector<Row> seeds;
        for (const auto& source:constructors) if (source.operation==operation)
            seeds.insert(seeds.end(),source.rows.begin(),source.rows.end());
        expect(!seeds.empty(),"captured multi-block input rows");
        for (size_t i=0;i<2049;++i) capture.rows.push_back(seeds[i%seeds.size()]);
        for (auto masks:{CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP}) {
            auto output=construct(context,stream,capture,masks);
            compare(context,output.get(),stream,capture.rows,capture.name);
            ++cases;
        }
    }
    return cases;
}
// geometry-constructors.md: fixed slots while the NULL rows' records take no
// more bytes than the offsets column, packed records otherwise.
size_t presence_layouts(cugeo_geometry_cuda_context* context,Stream& stream) {
    size_t cases=0;
    for (auto operation:{CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT,CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE}) {
        const uint64_t record=operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ? 21 : 93;
        std::vector<Row> seeds;
        for (const auto& source:constructors) if (source.operation==operation)
            for (const auto& row:source.rows) if (row.state) seeds.push_back(row);
        expect(!seeds.empty(),"captured present constructor rows");
        for (size_t stride:{size_t{1},size_t{64}}) {
            Captured capture{stride==1 ? "dense present" : "sparse present",operation,{}, {}};
            uint64_t present=0;
            for (size_t i=0;i<4097;++i) {
                const bool kept=stride==1 ? i!=7 : i%stride==5;
                capture.rows.push_back(kept ? seeds[present%seeds.size()] : Row{{},0,true,CUGEO_GEOMETRY_CUDA_NULL,nullptr});
                present+=kept;
            }
            auto output=construct(context,stream,capture,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8);
            compare(context,output.get(),stream,capture.rows,capture.name);
            auto view=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();cugeo_geometry_cuda_device_lease* lease=nullptr;
            auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
            check(cugeo_geometry_cuda_geometry_borrow_storage_device(output.get(),stream,&view,&lease,&d),d);
            const auto rows=capture.rows.size();
            const bool fixed=(rows-present)*record<=(rows+1)*8;
            expect(view.geometry.wkb_payload_bytes==(fixed ? rows : present)*record,
                std::string(capture.name)+": payload bytes follow the presence layout rule");
            check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);
            ++cases;
        }
    }
    return cases;
}
void controls(cugeo_geometry_cuda_context* context,Stream& stream) {
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    for (const auto& control:consumer_cases) {
        Captured source{control.name,CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT,{},{{control.bits,15,true,CUGEO_GEOMETRY_CUDA_NONEMPTY,nullptr}}};
        auto point=construct(context,stream,source,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8);
        source.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE;
        auto envelope=construct(context,stream,source,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8);
        Device value(8),validity(1);
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
        request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
        request.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;request.count=1;
        request.values=value.pointer;request.values_bytes=8;
        request.valid=static_cast<uint8_t*>(validity.pointer);request.valid_bytes=1;
        request.producer_stream=stream;
        check(cugeo_geometry_cuda_context_cuda_identity(context,&request.cuda_context,&request.device_ordinal,&d),d);
        const auto status=cugeo_geometry_cuda_measure_distance_pairs_device(context,point.get(),envelope.get(),&request,nullptr,&d);
        if (control.failed) {
            expect(status==CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED && std::string(d.message)==control.message,
                std::string(control.name)+": captured XX000 diagnostic");
        } else {
            check(status,d);
            expect(read(static_cast<uint64_t*>(value.pointer),1,stream)[0]==control.result &&
                read(static_cast<uint8_t*>(validity.pointer),1,stream)[0]==1,std::string(control.name)+": captured binary64 distance");
        }
        {
            Device raised(1);
            auto marked=request;
            marked.raised=static_cast<uint8_t*>(raised.pointer);marked.raised_bytes=1;
            check(cugeo_geometry_cuda_measure_distance_pairs_device(context,point.get(),envelope.get(),&marked,nullptr,&d),d);
            const bool valid=read(static_cast<uint8_t*>(validity.pointer),1,stream)[0];
            expect(read(static_cast<uint8_t*>(raised.pointer),1,stream)[0]==uint8_t(control.failed) &&
                valid!=control.failed,std::string(control.name)+": raised span marks the failing pair NULL");
        }
        Device missing_row(8);upload(missing_row,std::vector<uint64_t>{UINT64_MAX},stream);
        request.left_rows=static_cast<uint64_t*>(missing_row.pointer);request.left_rows_bytes=8;
        check(cugeo_geometry_cuda_measure_distance_pairs_device(context,point.get(),envelope.get(),&request,nullptr,&d),d);
        expect(read(static_cast<uint8_t*>(validity.pointer),1,stream)[0]==0,"NULL occurrence suppresses distance error");
        request.count=0;request.values_bytes=request.valid_bytes=0;request.values=nullptr;request.valid=nullptr;
        request.left_rows=nullptr;request.left_rows_bytes=0;
        check(cugeo_geometry_cuda_measure_distance_pairs_device(context,point.get(),envelope.get(),&request,nullptr,&d),d);
    }
    const Captured* ordinary=nullptr;
    for (const auto& capture:constructors) if (std::string(capture.name)=="make_point_ordinary") ordinary=&capture;
    expect(ordinary!=nullptr,"ordinary capture exists");
    {
        Device value(8),mask(1);upload(value,std::vector<uint64_t>{ordinary->rows[0].bits[0]},stream);
        upload(mask,std::vector<uint8_t>{2},stream);cuda(cudaStreamSynchronize(stream.value));
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
        request.identity.lo=1;request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;request.rows=1;request.producer_stream=stream;
        check(cugeo_geometry_cuda_context_cuda_identity(context,&request.cuda_context,&request.device_ordinal,&d),d);
        for (int a=0;a<2;++a) {
            auto& column=request.ordinates[a];column=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
            column.length=1;column.values=static_cast<double*>(value.pointer);column.values_bytes=8;
            column.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;column.validity=static_cast<uint8_t*>(mask.pointer);column.validity_bytes=1;
        }
        cugeo_geometry_cuda_geometry* output=reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
        const auto before=cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes;
        expect(cugeo_geometry_cuda_geometry_construct_device(context,&request,&output,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !output,
            "non-Boolean constructor mask fails without publication");
        expect(cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes==before,"malformed mask restores owned bytes");
    }
    auto late=construct(context,stream,*ordinary,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8,true);
    compare(context,late.get(),stream,ordinary->rows,"late producer");
    Captured empty{"zero",CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT,{}, {}};
    auto zero=construct(context,stream,empty,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8);
    compare(context,zero.get(),stream,{},"zero rows");
    auto small=cugeo::geometry::cuda::test_support::options();small.owned_device_bytes=1;
    auto limited=cugeo::geometry::cuda::create_context(small);
    const auto before=cugeo::geometry::cuda::test_support::memory(limited).owned_device_bytes;
    bool refused=false;
    try { auto result=construct(limited.get(),stream,*ordinary,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8); }
    catch (const cugeo::geometry::cuda::error& error) { refused=error.status()==CUGEO_GEOMETRY_CUDA_CAPACITY; }
    expect(refused && cugeo::geometry::cuda::test_support::memory(limited).owned_device_bytes==before,"allocation refusal restores owned bytes");
    {
        auto parent=cugeo::geometry::cuda::create_context(cugeo::geometry::cuda::test_support::options());
        auto output=construct(parent.get(),stream,*ordinary,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8);
        auto view=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();cugeo_geometry_cuda_device_lease* lease=nullptr;
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(output.get(),stream,&view,&lease,&d),d);
        output.reset();parent.reset();
        expect(read(view.geometry.wkb_payload,view.geometry.wkb_payload_bytes,stream)==unhex(ordinary->rows[0].wire),"lease survives original geometry and context release");
        check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);
    }
}
// IEEE minimum/maximum must propagate NaN regardless of ordinate order.
// SQL spatial extension 3.6.4 instead keeps NaN only in the last ordinate:
// ST_MakeEnvelope(1, 2, 'NaN', 4) gives XMin = XMax = 1, a reference defect.
void envelope_boxes(cugeo_geometry_cuda_context* context,Stream& stream) {
    const auto bits=[](uint64_t value) { double d;std::memcpy(&d,&value,8);return d; };
    const double nan=bits(0x7ff8000000000000ull),payload=bits(0xfff8000000000001ull),inf=INFINITY;
    const std::vector<std::array<double,4>> bounds{
        {nan,2,3,4},{1,2,nan,4},{1,nan,3,4},{1,2,3,nan},{nan,nan,nan,nan},{1,payload,3,4},
        {inf,-inf,DBL_MAX,-DBL_MAX},{3,4,1,2},{-0.0,0.0,0.0,-0.0},
        {inf,2,inf,4},{-inf,2,-inf,4},{1,inf,3,inf},{1,-inf,3,-inf}};
    Captured capture{"envelope boxes",CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE,{},{}};
    for (const auto& b:bounds) {
        Row row{{},15,true,CUGEO_GEOMETRY_CUDA_NONEMPTY,nullptr};
        for (int a=0;a<4;++a) std::memcpy(&row.bits[a],&b[a],8);
        capture.rows.push_back(row);
    }
    auto envelope=construct(context,stream,capture,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8);
    const auto n=bounds.size();
    Device values(n*8),valid(n);
    auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    for (uint32_t k=0;k<4;++k) {
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
        request.measure=CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN+k;
        request.values=values.pointer;request.values_bytes=n*8;
        request.valid=static_cast<uint8_t*>(valid.pointer);request.valid_bytes=n;
        request.producer_stream=stream;
        check(cugeo_geometry_cuda_context_cuda_identity(context,&request.cuda_context,&request.device_ordinal,&d),d);
        check(cugeo_geometry_cuda_geometry_measure_device(context,envelope.get(),&request,nullptr,&d),d);
        const auto got=read(static_cast<double*>(values.pointer),n,stream);
        const auto present=read(static_cast<uint8_t*>(valid.pointer),n,stream);
        for (size_t i=0;i<n;++i) {
            const double a=bounds[i][k%2],b=bounds[i][k%2+2];
            const bool first=k<2 ? a<b || (a==b && std::signbit(a)) : a>b || (a==b && !std::signbit(a));
            const double want=std::isnan(a) || std::isnan(b) ? nan : first ? a : b;
            expect(present[i] && !std::memcmp(&want,&got[i],8),"envelope box ordinate "+std::to_string(k)+" of row "+std::to_string(i));
        }
    }
}
// Index preparation over constructed Envelopes (cugeo_geometry_cuda_index_prepare): a
// region row with a NaN or infinite X or Y is a missing capability,
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED with no index, for the row alone and for a column that
// also holds finite rows; a finite Envelope, degenerate or reversed, prepares.
void envelope_index(cugeo_geometry_cuda_context* context,Stream& stream) {
    const double nan=std::numeric_limits<double>::quiet_NaN(),inf=INFINITY;
    const std::vector<std::array<double,4>> bounds{
        {1,2,3,4},{3,4,1,2},{1,1,1,1},{-DBL_MAX,-DBL_MAX,DBL_MAX,DBL_MAX},
        {nan,2,3,4},{1,2,3,nan},{nan,nan,nan,nan},{-inf,2,3,4},{1,2,3,inf}};
    const auto rows=[](const std::vector<std::array<double,4>>& list) {
        Captured capture{"envelope index",CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE,{},{}};
        for (const auto& b:list) {
            Row row{{},15,true,CUGEO_GEOMETRY_CUDA_NONEMPTY,nullptr};
            for (int a=0;a<4;++a) std::memcpy(&row.bits[a],&b[a],8);
            capture.rows.push_back(row);
        }
        return capture;
    };
    const auto prepare=[&](const std::vector<std::array<double,4>>& list) {
        auto envelope=construct(context,stream,rows(list),CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8);
        auto keys=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_group_keys);keys.form=CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;keys.rows=list.size();
        auto d=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_index* raw=reinterpret_cast<cugeo_geometry_cuda_index*>(1);
        const auto status=cugeo_geometry_cuda_index_prepare(context,envelope.get(),&keys,&raw,nullptr,&d);
        cugeo::geometry::cuda::index index(status==CUGEO_GEOMETRY_CUDA_SUCCESS ? raw : nullptr);
        expect(status==CUGEO_GEOMETRY_CUDA_SUCCESS || !raw,"refused index preparation publishes no index");
        return status;
    };
    for (size_t i=0;i<bounds.size();++i) {
        bool finite=true;
        for (double v:bounds[i]) finite=finite && std::isfinite(v);
        expect(prepare({bounds[i]})==(finite ? CUGEO_GEOMETRY_CUDA_SUCCESS : CUGEO_GEOMETRY_CUDA_UNSUPPORTED),
            "envelope index preparation status of bounds "+std::to_string(i));
    }
    expect(prepare(bounds)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"one non-finite Envelope refuses the column's index");
}
void fault_controls(cugeo_geometry_cuda_context* context,Stream& stream) {
    using cugeo::geometry::cuda::test_support::seam_symbol;
    auto arm=seam_symbol<void(*)(int,void*)>("cugeo_geometry_cuda_test_fence_arm","constructor fence interposer");
    auto release=seam_symbol<void(*)()>("cugeo_geometry_cuda_test_fence_release","constructor fence interposer");
    auto info=seam_symbol<int(*)(int)>("cugeo_geometry_cuda_test_fence_info","constructor fence interposer");
    struct Reset { void(*release)();void(*arm)(int,void*);~Reset(){release();arm(0,nullptr);} } reset{release,arm};
    Device value(8);upload(value,std::vector<uint64_t>{constructors[0].rows[0].bits[0]},stream);
    cuda(cudaStreamSynchronize(stream.value));
    auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_construct_desc>();
    auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    request.identity.lo=1;request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;request.rows=1;request.producer_stream=stream;
    check(cugeo_geometry_cuda_context_cuda_identity(context,&request.cuda_context,&request.device_ordinal,&diagnostic),diagnostic);
    for(int a=0;a<2;++a) {
        auto& c=request.ordinates[a];c=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_float64_column_desc>();
        c.length=1;c.values=static_cast<double*>(value.pointer);c.values_bytes=8;
    }
    const auto before=cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes;
    cugeo_geometry_cuda_geometry* raw=reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
    arm(1,nullptr);
    auto pending=std::async(std::launch::async,[&]{return cugeo_geometry_cuda_geometry_construct_device(context,&request,&raw,nullptr,&diagnostic);});
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while (!(info(0)&&info(1)) && std::chrono::steady_clock::now()<until) std::this_thread::yield();
    const bool reached=info(0)&&info(1);
    const bool waited=pending.wait_for(std::chrono::milliseconds(20))==std::future_status::timeout;
    release();const auto status=pending.get();
    expect(reached && waited && status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !raw,"failed constructor fence drains before returning without output");
    expect(info(2)&&!info(3)&&!info(4),"constructor fence fault retires pending copy before freeing");
    arm(0,nullptr);
    expect(cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes==before,"failed constructor fence restores owned bytes");
    arm(3,nullptr);raw=reinterpret_cast<cugeo_geometry_cuda_geometry*>(1);
    expect(cugeo_geometry_cuda_geometry_construct_device(context,&request,&raw,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !raw && info(0),
        "failed producer event publishes no constructor geometry");
    arm(0,nullptr);
    check(cugeo_geometry_cuda_geometry_construct_device(context,&request,&raw,nullptr,&diagnostic),diagnostic);
    cugeo::geometry::cuda::geometry retry(raw);retry.reset();
    expect(cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes==before,"constructor context works after recoverable fence failure");
}
}
int main(int argc,char** argv) {
    try {
        auto context=cugeo::geometry::cuda::create_context(cugeo::geometry::cuda::test_support::options());Stream stream;
        if (argc==2 && std::string(argv[1])=="--faults") {
            fault_controls(context.get(),stream);std::cout<<"PASS constructor fence and event failures\n";return 0;
        }
        const auto baseline=cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes;
        size_t cases=0;
        for (const auto& capture:constructors) {
            for (auto masks:{CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8,CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP}) {
                auto output=construct(context.get(),stream,capture,masks);
                compare(context.get(),output.get(),stream,capture.rows,capture.name);
                if (capture.rows.size()>1) gather(context.get(),output.get(),stream,capture);
                ++cases;
            }
        }
        const auto multi_block_cases=multi_block(context.get(),stream);
        const auto layout_cases=presence_layouts(context.get(),stream);
        controls(context.get(),stream);
        envelope_boxes(context.get(),stream);
        envelope_index(context.get(),stream);
        expect(cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes==baseline,"final release returns owned bytes");
        std::cout<<"PASS constructor captures="<<cases<<" multi-block batches="<<multi_block_cases
            <<" rows per batch=2049 presence layouts="<<layout_cases
            <<" full present row observations="<<observations<<"\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<"\n";return 1; }
}
