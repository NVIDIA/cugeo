// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void expect(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
void check_cuda(cudaError_t status) { if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
void check(cugeo_geometry_cuda_status status,const cugeo_geometry_cuda_diagnostic& d) { if (status) throw std::runtime_error(d.message); }
using Record=std::vector<uint8_t>;
void u32(Record& out,uint32_t value,bool little) { for (unsigned i=0;i<4;++i) out.push_back(uint8_t(value>>(8*(little ? i : 3-i)))); }
void f64(Record& out,double value,bool little) {
    uint64_t bits=0;std::memcpy(&bits,&value,8);for (unsigned i=0;i<8;++i) out.push_back(uint8_t(bits>>(8*(little ? i : 7-i))));
}
Record polygon(bool little,const std::vector<double>& xy) {
    Record out{uint8_t(little)};u32(out,3,little);u32(out,xy.empty() ? 0 : 1,little);
    if (!xy.empty()) { u32(out,uint32_t(xy.size()/2),little);for (double v:xy) f64(out,v,little); }
    return out;
}
Record multipolygon(bool little,const std::vector<Record>& children) {
    Record out{uint8_t(little)};u32(out,6,little);u32(out,uint32_t(children.size()),little);
    for (const auto& child:children) out.insert(out.end(),child.begin(),child.end());return out;
}
Record point(bool little,double x,double y) { Record out{uint8_t(little)};u32(out,1,little);f64(out,x,little);f64(out,y,little);return out; }
cugeo_geometry_cuda_geometry_identity identity(uint64_t version) {
    cugeo_geometry_cuda_geometry_identity out{};out.hi=out.assurance_hi=version;out.lo=out.assurance_lo=version+1;
    out.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;out.srid=0;return out;
}
struct Device {
    void* data=nullptr;
    explicit Device(uint64_t bytes) { check_cuda(cudaMalloc(&data,bytes)); }
    ~Device() { cudaFree(data); }
    template<class T> T* as() const { return static_cast<T*>(data); }
};
cugeo_geometry_cuda_geometry* decode(cugeo_geometry_cuda_context* context,cudaStream_t stream,uint32_t kind,uint64_t rows,const uint8_t* payload,
                       uint64_t payload_bytes,const void* offsets,bool wide,const uint8_t* validity,uint64_t version,
                       cugeo_geometry_cuda_stats* stats) {
    cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    input.kind=kind;input.rows=rows;input.payload=payload;input.payload_bytes=payload_bytes;
    input.offsets=static_cast<const int32_t*>(offsets);input.offsets_bytes=(rows+1)*(wide ? 8 : 4);
    input.flags=wide ? CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 : 0;
    input.validity=validity;input.validity_bytes=validity ? 1 : 0;
    input.validity_encoding=validity ? CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP : CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
    input.identity=identity(version);input.producer_stream=stream;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,&d),d);
    cugeo_geometry_cuda_geometry* out=nullptr;check(cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&out,stats,&d),d);return out;
}
void expect_info(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* geometry,uint64_t rows,uint64_t parts,uint64_t rings,uint64_t vertices) {
    cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context,geometry,&info,&d),d);
    expect(info.rows==rows&&info.parts==parts&&info.rings==rings&&info.vertices==vertices,"large decoded extents");
}
std::vector<uint8_t> pairing(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,uint32_t mode,uint64_t count,
                             std::vector<uint8_t>& validity) {
    cugeo_geometry_cuda_pairing_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;request.mode=mode;request.pair_count=count;
    cugeo_geometry_cuda_result* result=nullptr;cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_evaluate_pairing(context,points,regions,&request,&result,nullptr,&d),d);
    std::vector<uint8_t> values(count);validity.assign(count,0);
    check(cugeo_geometry_cuda_result_copy_booleans_host(result,values.data(),validity.data(),count,&d),d);cugeo_geometry_cuda_result_release(result);
    return values;
}
}

int main() {
    try {
        check_cuda(cudaSetDevice(0));size_t free_bytes=0,total_bytes=0;check_cuda(cudaMemGetInfo(&free_bytes,&total_bytes));
        const uint64_t base=(uint64_t(1)<<31)+1001;  // first valid record starts past 2^31 at an odd address
        const std::vector<double> square={0,0,2,0,2,2,0,2,0,0};
        const std::vector<Record> regions={polygon(true,square),
            multipolygon(false,{polygon(true,{10,10,12,10,12,12,10,12,10,10}),polygon(false,square)}),polygon(true,{})};
        const std::vector<Record> points={point(false,1,1),point(true,11,11),point(false,50,50)};
        // Rows: 0 = NULL spanning ~2 GiB of garbage, then the records, all past 2^31.
        std::vector<uint8_t> tail;std::vector<int64_t> region_offsets{0},point_offsets{0};
        for (const auto& r:regions) { region_offsets.push_back(int64_t(base+tail.size()));tail.insert(tail.end(),r.begin(),r.end()); }
        region_offsets.push_back(int64_t(base+tail.size()));
        for (const auto& q:points) { point_offsets.push_back(int64_t(base+tail.size()));tail.insert(tail.end(),q.begin(),q.end()); }
        point_offsets.push_back(int64_t(base+tail.size()));
        const uint64_t payload_bytes=base+tail.size()+3;
        expect(payload_bytes>uint64_t(INT32_MAX) && region_offsets[1]>INT32_MAX,"fixture must exceed the int32 domain");
        if (free_bytes<payload_bytes+(uint64_t(512)<<20)) {
            std::cout<<"SKIP: needs "<<(payload_bytes>>20)<<" MiB free device memory, have "<<(free_bytes>>20)<<" MiB\n";
            return 77;  // SKIP_RETURN_CODE in IoTargets.cmake: ctest reports a skip, not a pass
        }
        Device payload(payload_bytes);cudaStream_t stream=nullptr;check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check_cuda(cudaMemsetAsync(payload.data,0xab,payload_bytes,stream));
        check_cuda(cudaMemcpyAsync(payload.as<uint8_t>()+base,tail.data(),tail.size(),cudaMemcpyHostToDevice,stream));
        Device region_offsets_device(region_offsets.size()*8),point_offsets_device(point_offsets.size()*8),validity(1);
        check_cuda(cudaMemcpyAsync(region_offsets_device.data,region_offsets.data(),region_offsets.size()*8,cudaMemcpyHostToDevice,stream));
        check_cuda(cudaMemcpyAsync(point_offsets_device.data,point_offsets.data(),point_offsets.size()*8,cudaMemcpyHostToDevice,stream));
        const uint8_t bits=0b1110;  // row 0 (the 2 GiB garbage span) is NULL
        check_cuda(cudaMemcpyAsync(validity.data,&bits,1,cudaMemcpyHostToDevice,stream));check_cuda(cudaStreamSynchronize(stream));

        cugeo_geometry_cuda_context_options options=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;options.owned_device_bytes=512ull<<20;
        options.host_output_bytes=16ull<<20;options.output_rows=1024;options.point_tile=128;options.work_per_launch=1024;
        cugeo_geometry_cuda_context* context=nullptr;cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&d),d);

        cugeo_geometry_cuda_stats stats=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        auto* wide_regions=decode(context,stream,CUGEO_GEOMETRY_CUDA_REGION,4,payload.as<uint8_t>(),payload_bytes,region_offsets_device.data,true,
                                  validity.as<uint8_t>(),100,&stats);
        expect(stats.h2d_bytes==0,"large WKB decode copied payload through host");
        expect_info(context,wide_regions,4,3,3,15);
        auto* wide_points=decode(context,stream,CUGEO_GEOMETRY_CUDA_POINT,4,payload.as<uint8_t>(),payload_bytes,point_offsets_device.data,true,
                                 validity.as<uint8_t>(),101,nullptr);
        expect_info(context,wide_points,4,0,0,4);
        std::vector<uint8_t> valid;
        // Aligned rows: NULL, (1,1) in the square, (11,11) in the far multipolygon part, (50,50) vs EMPTY.
        auto values=pairing(context,wide_points,wide_regions,CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED,4,valid);
        expect(values==std::vector<uint8_t>({0,1,1,0})&&valid==std::vector<uint8_t>({0,1,1,1}),"large decoded predicate results");

        // Int32 offsets whose declared payload span exceeds INT32_MAX: the view
        // is admitted and the records it addresses (below 2^31) decode.
        std::vector<int32_t> narrow{0};for (const auto& r:regions) narrow.push_back(narrow.back()+int32_t(r.size()));
        check_cuda(cudaMemcpyAsync(payload.data,tail.data(),narrow.back(),cudaMemcpyHostToDevice,stream));
        Device narrow_device(narrow.size()*4);
        check_cuda(cudaMemcpyAsync(narrow_device.data,narrow.data(),narrow.size()*4,cudaMemcpyHostToDevice,stream));
        check_cuda(cudaStreamSynchronize(stream));
        auto* narrow_regions=decode(context,stream,CUGEO_GEOMETRY_CUDA_REGION,3,payload.as<uint8_t>(),payload_bytes,narrow_device.data,false,
                                    nullptr,102,nullptr);
        expect_info(context,narrow_regions,3,3,3,15);

        cugeo_geometry_cuda_geometry_release(wide_regions);cugeo_geometry_cuda_geometry_release(wide_points);cugeo_geometry_cuda_geometry_release(narrow_regions);
        cugeo_geometry_cuda_context_release(context);check_cuda(cudaStreamDestroy(stream));
        std::cout<<"WKB decode admits a "<<(payload_bytes>>20)<<" MiB payload with records past 2^31 (int64 offsets) "
                   "and an int32-offset view of a >INT32_MAX payload\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
    return 0;
}
