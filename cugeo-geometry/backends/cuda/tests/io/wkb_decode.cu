// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "empty_members_wkb_fixture.hpp"
#include "../sdk/geometry_spans.hpp"
#include "../sdk/row_ordinal_index.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void expect(bool value,const std::string& message) { if (!value) throw std::runtime_error(message); }
void cuda(cudaError_t status) { if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
void check(cugeo_geometry_cuda_status status,const cugeo_geometry_cuda_diagnostic& d) { if(status) throw std::runtime_error(d.message); }
void u32(std::vector<uint8_t>& out,uint32_t value,bool little) {
    for(unsigned i=0;i<4;++i)out.push_back(uint8_t(value>>(8*(little ? i : 3-i))));
}
void f64(std::vector<uint8_t>& out,double value,bool little) {
    uint64_t bits=0;std::memcpy(&bits,&value,8);
    for(unsigned i=0;i<8;++i)out.push_back(uint8_t(bits>>(8*(little ? i : 7-i))));
}
std::vector<uint8_t> point(bool little,double x,double y) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,1,little);f64(out,x,little);f64(out,y,little);return out;
}
std::vector<uint8_t> dimensional_point(bool little,uint32_t type,double x,double y,double third,double fourth=0) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,type,little);f64(out,x,little);f64(out,y,little);
    f64(out,third,little);if(type==3001)f64(out,fourth,little);return out;
}
std::vector<uint8_t> linestring(bool little,uint32_t type,const std::vector<double>& xy,
                                double third=7,double fourth=11) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,type,little);
    u32(out,uint32_t(xy.size()/2),little);
    for(size_t i=0;i<xy.size();i+=2) {
        f64(out,xy[i],little);f64(out,xy[i+1],little);
        if(type==1002 || type==2002 || type==3002) f64(out,third+double(i),little);
        if(type==3002) f64(out,fourth+double(i),little);
    }
    return out;
}
std::vector<uint8_t> polygon(bool little,const std::vector<double>& xy) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,3,little);
    if(xy.empty()) {u32(out,0,little);return out;}
    u32(out,1,little);u32(out,uint32_t(xy.size()/2),little);
    for(size_t i=0;i<xy.size();i+=2){f64(out,xy[i],little);f64(out,xy[i+1],little);}return out;
}
// Ordinates per vertex for an ISO (1000/2000/3000 + family) or EWKB flagged
// type word.
unsigned ordinates_of(uint32_t type) {
    const uint32_t base=type&0x1fffffffu;
    if (base>=1000) return base>=3000 ? 4u : 3u;
    return 2u+((type>>31)&1u)+((type>>30)&1u);
}
// One-ring polygon (or an empty one) of any dimension; EWKB SRID when srid.
std::vector<uint8_t> polygon_as(bool little,uint32_t type,const std::vector<double>& xy,bool srid=false) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,type,little);if(srid)u32(out,4326,little);
    if(xy.empty()) {u32(out,0,little);return out;}
    u32(out,1,little);u32(out,uint32_t(xy.size()/2),little);
    for(size_t i=0;i<xy.size();i+=2){
        f64(out,xy[i],little);f64(out,xy[i+1],little);
        for(unsigned axis=2;axis<ordinates_of(type);++axis)f64(out,100.0*axis+double(i),little);
    }
    return out;
}
std::vector<uint8_t> collection(bool little,uint32_t type,const std::vector<std::vector<uint8_t>>& children,bool srid=false) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,type,little);if(srid)u32(out,4326,little);
    u32(out,uint32_t(children.size()),little);
    for(const auto& child:children)out.insert(out.end(),child.begin(),child.end());return out;
}
// An XY GeometryCollection of one ISO Point whose root carries the EWKB SRID word `srid`.
std::vector<uint8_t> srid_collection(bool little,uint32_t srid) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,0x20000007u,little);u32(out,srid,little);u32(out,1,little);
    out.push_back(uint8_t(little));u32(out,1,little);f64(out,1,little);f64(out,2,little);return out;
}
std::vector<uint8_t> ewkb_point(bool little,uint32_t type,double x,double y) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,type,little);if(type&0x20000000u)u32(out,4326,little);
    f64(out,x,little);f64(out,y,little);for(unsigned axis=2;axis<ordinates_of(type);++axis)f64(out,7.0*axis,little);
    return out;
}
std::vector<uint8_t> multipolygon(bool little,const std::vector<std::vector<uint8_t>>& children) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,6,little);u32(out,uint32_t(children.size()),little);
    for(const auto& child:children)out.insert(out.end(),child.begin(),child.end());return out;
}
struct DeviceColumn {
    uint8_t* payload=nullptr;int32_t* offsets=nullptr;int64_t* offsets64=nullptr;uint8_t* validity=nullptr;
    uint64_t payload_bytes=0,validity_bytes=0,bit_offset=0,rows=0;
    DeviceColumn(const std::vector<std::vector<uint8_t>>& records,const std::vector<bool>& valid_rows,
                 uint64_t validity_bit_offset,cudaStream_t stream,uint64_t prefix_bytes=0,uint64_t suffix_bytes=0)
        :bit_offset(validity_bit_offset),rows(records.size()) {
        expect(records.size()==valid_rows.size(),"fixture shape");host_offsets.assign(rows+1,0);
        host_payload.assign(prefix_bytes,0xa5);
        for(uint64_t i=0;i<rows;++i){host_offsets[i]=int32_t(host_payload.size());host_payload.insert(host_payload.end(),records[i].begin(),records[i].end());}
        host_offsets[rows]=int32_t(host_payload.size());host_payload.insert(host_payload.end(),suffix_bytes,0x5a);payload_bytes=host_payload.size();
        validity_bytes=(bit_offset+rows+7)/8;host_validity.assign(validity_bytes,0);
        for(uint64_t i=0;i<rows;++i)if(valid_rows[i])host_validity[(bit_offset+i)/8]|=uint8_t(1u<<((bit_offset+i)%8));
        if(payload_bytes){cuda(cudaMalloc(&payload,payload_bytes));cuda(cudaMemcpyAsync(payload,host_payload.data(),payload_bytes,cudaMemcpyHostToDevice,stream));}
        cuda(cudaMalloc(&offsets,(rows+1)*sizeof(int32_t)));cuda(cudaMemcpyAsync(offsets,host_offsets.data(),(rows+1)*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
        wide_offsets.assign(host_offsets.begin(),host_offsets.end());
        cuda(cudaMalloc(&offsets64,(rows+1)*sizeof(int64_t)));cuda(cudaMemcpyAsync(offsets64,wide_offsets.data(),(rows+1)*sizeof(int64_t),cudaMemcpyHostToDevice,stream));
        if(validity_bytes){cuda(cudaMalloc(&validity,validity_bytes));cuda(cudaMemcpyAsync(validity,host_validity.data(),validity_bytes,cudaMemcpyHostToDevice,stream));}
    }
    std::vector<int64_t> wide_offsets;
    // The same column on the host, for cugeo_geometry_cuda_geometry_decode_wkb_host.
    std::vector<int32_t> host_offsets;std::vector<uint8_t> host_payload,host_validity;
    ~DeviceColumn(){if(payload)cudaFree(payload);if(offsets)cudaFree(offsets);if(offsets64)cudaFree(offsets64);if(validity)cudaFree(validity);}
    DeviceColumn(const DeviceColumn&)=delete;DeviceColumn& operator=(const DeviceColumn&)=delete;
};
cugeo_geometry_cuda_geometry_identity identity(uint64_t version) {
    cugeo_geometry_cuda_geometry_identity out{};out.hi=out.assurance_hi=version;out.lo=out.assurance_lo=version+1;
    out.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;out.srid=version>=20 ? 0 : 4326;return out;
}
cugeo_geometry_cuda_geometry* decode(cugeo_geometry_cuda_context* context,const DeviceColumn& column,uint32_t kind,cudaStream_t stream,uint64_t version,bool bitmap=true,bool wide=false,
                       int32_t srid=INT32_MIN,uint32_t flags=0) {
    cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    input.kind=kind;input.rows=column.rows;input.payload_bytes=column.payload_bytes;input.payload=column.payload;
    input.offsets=column.offsets;input.offsets_bytes=(column.rows+1)*sizeof(int32_t);
    if(wide){input.flags=CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;input.offsets=reinterpret_cast<const int32_t*>(column.offsets64);
        input.offsets_bytes=(column.rows+1)*sizeof(int64_t);}
    if(bitmap){input.validity=column.validity;input.validity_bytes=column.validity_bytes;input.validity_bit_offset=column.bit_offset;
        input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;}
    else input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
    input.identity=identity(version);if(srid!=INT32_MIN)input.identity.srid=srid;input.flags|=flags;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,&d),d);
    input.producer_stream=stream;cugeo_geometry_cuda_geometry* out=nullptr;
    cugeo_geometry_cuda_stats stats=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);check(cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&out,&stats,&d),d);
    expect(out&&stats.h2d_bytes==0,"WKB decode copied payload through host");return out;
}
void expect_info(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* geometry,uint32_t kind,uint64_t rows,uint64_t parts,uint64_t rings,uint64_t vertices,uint32_t families,
                 uint32_t axes=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) {
    cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context,geometry,&info,&d),d);
    expect(info.kind==kind&&info.rows==rows&&info.parts==parts&&info.rings==rings&&info.vertices==vertices,"decoded geometry extents");
    if(!(info.family_mask==families&&info.axes_mask==axes))
        throw std::runtime_error("decoded geometry authority: family "+std::to_string(info.family_mask)+" axes "+std::to_string(info.axes_mask));
}
void expect_pairing(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,uint32_t mode,uint64_t count,
                    const std::vector<uint8_t>& expected_values,const std::vector<uint8_t>& expected_validity,
                    uint32_t operation=CUGEO_GEOMETRY_CUDA_INTERSECTS) {
    cugeo_geometry_cuda_pairing_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);request.operation=operation;
    request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;request.mode=mode;request.pair_count=count;
    cugeo_geometry_cuda_result* result=nullptr;cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_evaluate_pairing(context,points,regions,&request,&result,nullptr,&d),d);
    std::vector<uint8_t> values(count),validity(count);check(cugeo_geometry_cuda_result_copy_booleans_host(result,values.data(),validity.data(),count,&d),d);
    cugeo_geometry_cuda_result_release(result);expect(values==expected_values&&validity==expected_validity,"decoded WKB predicate results");
}
uint64_t owned_bytes(cugeo_geometry_cuda_context* context) {
    cugeo_geometry_cuda_memory_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_get_memory_info(context,&info,&d),d);return info.owned_device_bytes;
}
void invalid_case(cugeo_geometry_cuda_context* context,cudaStream_t stream,std::vector<uint8_t> record,const char* expected,
                  uint32_t kind=CUGEO_GEOMETRY_CUDA_REGION,cugeo_geometry_cuda_status expected_status=CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) {
    DeviceColumn column({record},{true},0,stream);cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    input.kind=kind;input.rows=1;input.payload=column.payload;input.payload_bytes=column.payload_bytes;
    input.offsets=column.offsets;input.offsets_bytes=8;input.validity=column.validity;input.validity_bytes=1;
    input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;input.identity=identity(90);input.producer_stream=stream;
    cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,nullptr);cugeo_geometry_cuda_geometry* out=nullptr;
    const auto before=owned_bytes(context);cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&out,nullptr,&d);
    if(!(status==expected_status&&!out&&std::strstr(d.message,expected)))
        throw std::runtime_error(std::string("malformed WKB diagnostic: expected ")+expected+", got status "+
                                 std::to_string(status)+" "+d.message);
    expect(owned_bytes(context)==before,"malformed WKB retained provider allocation");
}
// Descriptor-level admission of the 64-bit offset flag and decoder domains.
void descriptor_case(cugeo_geometry_cuda_context* context,cudaStream_t stream,const char* expected,cugeo_geometry_cuda_status expected_status,
                     void (*mutate)(cugeo_geometry_cuda_cuda_wkb_column_desc&,const DeviceColumn&)) {
    DeviceColumn column({polygon(true,{0,0,2,0,2,2,0,2,0,0})},{true},0,stream);
    cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);input.kind=CUGEO_GEOMETRY_CUDA_REGION;
    input.rows=1;input.payload=column.payload;input.payload_bytes=column.payload_bytes;input.offsets=column.offsets;
    input.offsets_bytes=8;input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;input.identity=identity(92);
    input.producer_stream=stream;cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,nullptr);
    mutate(input,column);cugeo_geometry_cuda_geometry* out=nullptr;const auto before=owned_bytes(context);
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&out,nullptr,&d);
    expect(status==expected_status&&!out&&std::strstr(d.message,expected),std::string("WKB descriptor admission diagnostic: expected ")+expected+", got "+std::to_string(status)+" "+d.message);
    expect(owned_bytes(context)==before,"rejected WKB descriptor retained provider allocation");
}
void invalid_offsets(cugeo_geometry_cuda_context* context,cudaStream_t stream,int32_t start,int32_t end) {
    DeviceColumn column({polygon(true,{0,0,2,0,2,2,0,2,0,0})},{true},0,stream);
    const int32_t values[2]={start,end};cuda(cudaMemcpyAsync(column.offsets,values,sizeof(values),cudaMemcpyHostToDevice,stream));
    cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);input.kind=CUGEO_GEOMETRY_CUDA_REGION;
    input.rows=1;input.payload=column.payload;input.payload_bytes=column.payload_bytes;input.offsets=column.offsets;
    input.offsets_bytes=sizeof(values);input.validity=column.validity;input.validity_bytes=1;
    input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;input.identity=identity(91);input.producer_stream=stream;
    cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,nullptr);cugeo_geometry_cuda_geometry* out=nullptr;
    const auto before=owned_bytes(context);cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&out,nullptr,&d);
    expect(status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!out&&std::strstr(d.message,"invalid offset"),"malformed WKB offset diagnostic");
    expect(owned_bytes(context)==before,"malformed WKB offsets retained provider allocation");
}
// Decode with the optional per-row outputs and report. The geometry, if any,
// is released; callers inspect the outputs, status and diagnostic.
struct Outputs {
    cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;std::string message;
    std::vector<uint8_t> row_status;std::vector<int32_t> row_srid;cugeo_geometry_cuda_cuda_wkb_decode_report report{};
    cugeo_geometry_cuda_geometry_info info{};
};
Outputs decode_host_outputs(cugeo_geometry_cuda_context* context,const DeviceColumn& column,uint32_t kind,uint64_t version,
                            uint32_t flags,int32_t srid,cugeo_geometry_cuda_srid_mode mode=CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
    // Host ingress: the same column, outputs and report, all in host memory.
    Outputs out;out.row_status.assign(column.rows,0xcc);out.row_srid.assign(column.rows,int32_t(0xcccccccc));
    cugeo_geometry_cuda_wkb_host_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_wkb_host_column_desc);
    input.kind=kind;input.flags=flags;input.rows=column.rows;input.payload_bytes=column.payload_bytes;
    input.payload=column.payload_bytes ? column.host_payload.data() : nullptr;
    input.offsets=column.host_offsets.data();input.offsets_bytes=(column.rows+1)*sizeof(int32_t);
    input.validity=column.validity_bytes ? column.host_validity.data() : nullptr;input.validity_bytes=column.validity_bytes;
    input.validity_bit_offset=column.bit_offset;input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    input.identity=identity(version);input.identity.srid=srid;input.identity.srid_mode=mode;
    input.row_status=column.rows ? out.row_status.data() : nullptr;input.row_status_bytes=column.rows;
    input.row_srid=column.rows ? out.row_srid.data() : nullptr;input.row_srid_bytes=column.rows*4;
    out.report=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);out.report.failed_rows=77;input.report=&out.report;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);cugeo_geometry_cuda_geometry* geometry=nullptr;
    const auto before=owned_bytes(context);cugeo_geometry_cuda_stats stats=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    out.status=cugeo_geometry_cuda_geometry_decode_wkb_host(context,&input,&geometry,&stats,&d);out.message=d.message;
    expect((out.status==CUGEO_GEOMETRY_CUDA_SUCCESS)==(geometry!=nullptr),"host decode output/status agreement");
    if(geometry){
        out.info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);check(cugeo_geometry_cuda_geometry_get_info(context,geometry,&out.info,&d),d);
        cugeo_geometry_cuda_geometry_release(geometry);
    }
    // Staging never outlives the call, whether or not the decode succeeded.
    expect(owned_bytes(context)==before,"host WKB decode retained staging");
    return out;
}
Outputs decode_outputs(cugeo_geometry_cuda_context* context,const DeviceColumn& column,uint32_t kind,cudaStream_t stream,uint64_t version,
                       uint32_t flags=0,int32_t srid=0,uint32_t declared_family_mask=0,
                       cugeo_geometry_cuda_srid_mode mode=CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
    Outputs out;uint8_t* statuses=nullptr;int32_t* srids=nullptr;
    if(column.rows){cuda(cudaMalloc(&statuses,column.rows));cuda(cudaMalloc(&srids,column.rows*4));
        // Poisoned on the producer stream: cudaMemset of device memory is
        // asynchronous, and the legacy stream does not order a non-blocking one.
        cuda(cudaMemsetAsync(statuses,0xcc,column.rows,stream));cuda(cudaMemsetAsync(srids,0xcc,column.rows*4,stream));}
    cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    input.kind=kind;input.flags=flags;input.rows=column.rows;input.payload_bytes=column.payload_bytes;input.payload=column.payload;
    input.offsets=column.offsets;input.offsets_bytes=(column.rows+1)*sizeof(int32_t);
    input.validity=column.validity;input.validity_bytes=column.validity_bytes;input.validity_bit_offset=column.bit_offset;
    input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;input.identity=identity(version);input.identity.srid=srid;input.identity.srid_mode=mode;
    input.producer_stream=stream;
    input.declared_family_mask=declared_family_mask;
    input.row_status=statuses;input.row_status_bytes=statuses ? column.rows : 0;
    input.row_srid=srids;input.row_srid_bytes=srids ? column.rows*4 : 0;
    out.report=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);out.report.failed_rows=77;input.report=&out.report;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,&d),d);
    cugeo_geometry_cuda_geometry* geometry=nullptr;const auto before=owned_bytes(context);
    out.status=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&geometry,nullptr,&d);out.message=d.message;
    expect((out.status==CUGEO_GEOMETRY_CUDA_SUCCESS)==(geometry!=nullptr),"decode output/status agreement");
    if(geometry){
        out.info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);check(cugeo_geometry_cuda_geometry_get_info(context,geometry,&out.info,&d),d);
        cugeo_geometry_cuda_geometry_release(geometry);
    } else expect(owned_bytes(context)==before,"rejected WKB decode retained provider allocation");
    out.row_status.resize(column.rows);out.row_srid.resize(column.rows);
    if(column.rows){
        cuda(cudaStreamSynchronize(stream));
        cuda(cudaMemcpy(out.row_status.data(),statuses,column.rows,cudaMemcpyDeviceToHost));
        cuda(cudaMemcpy(out.row_srid.data(),srids,column.rows*4,cudaMemcpyDeviceToHost));
        cudaFree(statuses);cudaFree(srids);
    }
    return out;
}
std::vector<uint8_t> ewkb(std::vector<uint8_t> record,uint32_t srid) {
    // Sets the EWKB SRID flag of a plain record and inserts srid after the type word.
    const bool little=record[0]==1;std::vector<uint8_t> id;u32(id,srid,little);
    record[little ? 4 : 1]|=0x20;record.insert(record.begin()+5,id.begin(),id.end());return record;
}

using Spans=std::vector<std::vector<uint8_t>>;
Spans spans_of(cugeo_geometry_cuda_geometry* geometry,cudaStream_t stream) {
    cugeo_geometry_cuda_cuda_geometry_desc view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);cugeo_geometry_cuda_device_lease* lease=nullptr;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry,stream,&view,&lease,&d),d);
    Spans out;
    cugeo::geometry::cuda::sdk_test::each_span(view.geometry, [&](const void *&pointer, uint64_t bytes, const char *) {
        out.emplace_back(bytes);
        if(bytes)
            cuda(cudaMemcpyAsync(out.back().data(), pointer, bytes, cudaMemcpyDeviceToHost, stream));
    });
    cuda(cudaStreamSynchronize(stream));check(cugeo_geometry_cuda_device_lease_release(lease,&d),d);return out;
}
Spans spans_of(const empty_members_wkb::Layout& layout) {
    auto bytes=[](const auto& values) {
        const auto* begin=reinterpret_cast<const uint8_t*>(values.data());
        return std::vector<uint8_t>(begin,begin+values.size()*sizeof(values[0]));
    };
    return {bytes(layout.coordinates),bytes(layout.states),bytes(layout.dimensions),bytes(layout.families),
            bytes(layout.row_parts),bytes(layout.part_rings),bytes(layout.ring_coordinates)};
}
void expect_layout(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* geometry,cudaStream_t stream,
                   const empty_members_wkb::Rows& rows,uint32_t dimension,const std::string& what) {
    const empty_members_wkb::Layout want(rows);
    uint32_t families=0;
    for(const auto& row:rows) if(row) families|=1u<<(row->family-1);
    cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context,geometry,&info,&d),d);
    expect(info.kind==CUGEO_GEOMETRY_CUDA_REGION && info.rows==rows.size() && info.parts==want.parts() && info.rings==want.rings() &&
           info.vertices==want.vertices() && info.family_mask==families &&
           info.axes_mask==(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY|(1u<<dimension)),what+": info extents and masks");
    expect(info.empty_parts==want.empty_parts(),what+": empty_parts "+std::to_string(info.empty_parts)+", want "+
           std::to_string(want.empty_parts()));
    const char* names[]={"coordinates","states","dimensions","families","row_parts","part_rings","ring_coordinates"};
    const auto got=spans_of(geometry,stream),expected=spans_of(want);
    for(size_t span=0;span<expected.size();++span) expect(got[span]==expected[span],what+": "+names[span]);
}
cugeo_geometry_cuda_geometry* decode_host(cugeo_geometry_cuda_context* context,const DeviceColumn& column,uint32_t kind,uint64_t version,int32_t srid,uint32_t flags=0) {
    cugeo_geometry_cuda_wkb_host_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_wkb_host_column_desc);
    input.kind=kind;input.flags=flags;input.rows=column.rows;input.payload_bytes=column.payload_bytes;input.payload=column.host_payload.data();
    input.offsets=column.host_offsets.data();input.offsets_bytes=(column.rows+1)*sizeof(int32_t);
    input.validity=column.host_validity.data();input.validity_bytes=column.validity_bytes;
    input.validity_bit_offset=column.bit_offset;input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    input.identity=identity(version);input.identity.srid=srid;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);cugeo_geometry_cuda_geometry* out=nullptr;
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(context,&input,&out,nullptr,&d),d);return out;
}
void empty_members(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    using empty_members_wkb::Case;
    const auto cases=empty_members_wkb::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR)+
                                             "/tests/geometry/fixtures/empty-members-wkb.tsv");
    const std::pair<const char*,std::vector<uint8_t> Case::*> encodings[]={
        {"ISO NDR",&Case::iso},{"EWKB NDR",&Case::ewkb},{"ISO XDR",&Case::iso_xdr},{"EWKB XDR",&Case::ewkb_xdr},
        {"EWKB SRID 4326",&Case::ewkb_srid}};
    uint64_t version=3000,empty_parts=0,columns=0;
    for(uint32_t dimension=CUGEO_GEOMETRY_CUDA_XY;dimension<=CUGEO_GEOMETRY_CUDA_XYZM;++dimension)
        for(const auto& [encoding,bytes]:encodings)
            for(uint32_t kind:{uint32_t(CUGEO_GEOMETRY_CUDA_REGION),uint32_t(CUGEO_GEOMETRY_CUDA_ANY)}) {
                const int32_t srid=bytes==&Case::ewkb_srid ? 4326 : 0;
                empty_members_wkb::Rows rows{std::nullopt};
                std::vector<std::vector<uint8_t>> records{{}};std::vector<bool> valid{false};
                for(const auto& member_case:cases) {
                    if(member_case.dimension!=dimension || (kind==CUGEO_GEOMETRY_CUDA_REGION && member_case.family==1)) continue;
                    const bool iso=bytes==&Case::iso || bytes==&Case::iso_xdr;
                    rows.push_back(iso ? empty_members_wkb::iso_members(member_case) : member_case);
                    records.push_back(member_case.*bytes);valid.push_back(true);
                    if(rows.size()%5==0) { rows.push_back(std::nullopt);records.push_back({});valid.push_back(false); }
                }
                const std::string what="EMPTY members dimension "+std::to_string(dimension)+" "+encoding+" kind "+
                                       std::to_string(kind);
                DeviceColumn column(records,valid,3,stream);
                const struct { uint32_t flags;int32_t srid; } modes[]={
                    {0,srid},{CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID,0},
                    {CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID,3857},
                    {CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY,3857}};
                for(const auto& mode:modes) {
                    auto expected_rows=rows;
                    const bool project=mode.flags&CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY;
                    if(project) for(auto& row:expected_rows) if(row) {
                        row->dimension=CUGEO_GEOMETRY_CUDA_XY;
                        for(auto& part:row->members) for(auto& ring:part) for(auto& c:ring) c[2]=c[3]=0;
                    }
                    const uint32_t expected_dimension=project ? uint32_t(CUGEO_GEOMETRY_CUDA_XY) : dimension;
                    cugeo_geometry_cuda_geometry* device=decode(context,column,kind,stream,++version,true,false,mode.srid,mode.flags);
                    expect_layout(context,device,stream,expected_rows,expected_dimension,what);
                    cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                    check(cugeo_geometry_cuda_geometry_get_info(context,device,&info,nullptr),{});
                    expect(info.identity.srid==mode.srid,what+": output SRID");
                    empty_parts+=empty_members_wkb::Layout(rows).empty_parts();
                    cugeo_geometry_cuda_geometry_release(device);
                    cugeo_geometry_cuda_geometry* host=decode_host(context,column,kind,++version,mode.srid,mode.flags);
                    expect_layout(context,host,stream,expected_rows,expected_dimension,what+" host decode");
                    info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
                    check(cugeo_geometry_cuda_geometry_get_info(context,host,&info,nullptr),{});
                    expect(info.identity.srid==mode.srid,what+": host output SRID");
                    cugeo_geometry_cuda_geometry_release(host);
                    ++columns;
                }
            }
    expect(empty_parts>0,"the EMPTY-member fixture lists no EMPTY member");
    std::cout<<"EMPTY members PASS ("<<columns<<" columns, "<<empty_parts<<" ringless parts)\n";
}
struct SridRecord { const char* name;const char* input;const char* answer;int32_t srid; };
#include "wkb_srid_records.hpp"
void explicit_srid(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    expect(std::size(srid_records)>0,"no retained SRID records");
    uint64_t version=5000,checks=0;
    for(const auto& record:srid_records) {
        const bool explicit_mode=std::string(record.name).find("override")!=std::string::npos;
        const auto input=empty_members_wkb::unhex(record.input),answer=empty_members_wkb::unhex(record.answer);
        std::vector<double> coordinates(4,0);
        std::memcpy(coordinates.data(),answer.data()+answer.size()-16,16);
        for(bool wide:{false,true}) for(bool hex:{false,true}) for(bool postgis:{false,true})
            for(bool project:{false,true}) {
                uint32_t flags=(explicit_mode ? CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID : 0)|
                    (postgis ? CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID : 0)|(project ? CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY : 0)|
                    (hex ? CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX : 0);
                const auto bytes=hex ? std::vector<uint8_t>(record.input,record.input+std::strlen(record.input)) : input;
                DeviceColumn column({bytes},{true},0,stream);
                auto* geometry=decode(context,column,CUGEO_GEOMETRY_CUDA_POINT,stream,++version,true,wide,record.srid,flags);
                const auto spans=spans_of(geometry,stream);
                std::vector<uint8_t> expected(32);std::memcpy(expected.data(),coordinates.data(),32);
                expect(spans[0]==expected && spans[1]==std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY} &&
                       spans[2]==std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_XY},std::string(record.name)+": pinned full Point");
                cugeo_geometry_cuda_geometry_release(geometry);++checks;
                if(!wide && !hex) {
                    const auto out=decode_outputs(context,column,CUGEO_GEOMETRY_CUDA_POINT,stream,++version,flags,record.srid);
                    expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.row_srid==std::vector<int32_t>{record.srid} &&
                           out.report.srid_min==record.srid && out.report.srid_max==record.srid &&
                           out.info.identity.srid==record.srid,
                           std::string(record.name)+": effective row SRID and bounds");
                }
            }
    }
    for(int32_t srid:{0,3857}) {
        DeviceColumn column({ewkb_point(true,0x20000001u,1,2),point(false,3,4),{},point(true,NAN,NAN)},
                            {true,true,false,true},3,stream);
        const uint32_t flags=CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID;
        for(bool host:{false,true}) {
            const auto out=host ? decode_host_outputs(context,column,CUGEO_GEOMETRY_CUDA_POINT,++version,flags,srid) :
                decode_outputs(context,column,CUGEO_GEOMETRY_CUDA_POINT,stream,++version,flags,srid);
            expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.row_srid==std::vector<int32_t>({srid,srid,0,srid}) &&
                   out.row_status==std::vector<uint8_t>({1,2,0,1}) && out.report.srid_min==srid &&
                   out.report.srid_max==srid,"explicit NULL/EMPTY/plain/encoded row metadata");
        }
        DeviceColumn nulls({{},{}},{false,false},0,stream);
        for(bool host:{false,true}) {
            const auto out=host ? decode_host_outputs(context,nulls,CUGEO_GEOMETRY_CUDA_POINT,++version,flags,srid) :
                decode_outputs(context,nulls,CUGEO_GEOMETRY_CUDA_POINT,stream,++version,flags,srid);
            expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.row_srid==std::vector<int32_t>({0,0}) &&
                   out.report.srid_min==INT32_MAX && out.report.srid_max==INT32_MIN,"explicit all NULL bounds");
        }
        DeviceColumn collections({srid_collection(true,4326),{},srid_collection(false,3857)},{true,false,true},0,stream);
        for(bool host:{false,true}) {
            const auto out=host ? decode_host_outputs(context,collections,CUGEO_GEOMETRY_CUDA_ANY,++version,flags,srid) :
                decode_outputs(context,collections,CUGEO_GEOMETRY_CUDA_ANY,stream,++version,flags,srid);
            expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.identity.srid==srid &&
                   out.row_srid==std::vector<int32_t>({srid,0,srid}) && out.report.srid_min==srid &&
                   out.report.srid_max==srid,"explicit SRID over GeometryCollection roots: "+out.message);
        }
        const auto unknown=decode_host_outputs(context,column,CUGEO_GEOMETRY_CUDA_POINT,++version,flags|(1u<<31),srid);
        expect(unknown.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !unknown.report.row_statuses_final,"unknown host WKB flag");
        const auto embedded=collection(true,0x20000004u,{ewkb_point(false,0x20000001u,1,2)},true);
        auto truncated=ewkb_point(true,0x20000001u,1,2);truncated.resize(7);
        const auto unclosed=polygon_as(true,0x20000003u,{0,0,2,0,2,2,4,4},true);
        const struct { std::vector<uint8_t> bytes;uint8_t row;cugeo_geometry_cuda_status status;bool admitted; } failures[]={
            {embedded,CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,false},
            {truncated,CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,false},
            {unclosed,CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,true}};
        for(const auto& failure:failures) {
            DeviceColumn invalid({failure.bytes},{true},0,stream);
            const auto out=decode_outputs(context,invalid,CUGEO_GEOMETRY_CUDA_ANY,stream,++version,flags,srid);
            expect(out.status==failure.status && out.row_status==std::vector<uint8_t>{failure.row} &&
                   out.row_srid==std::vector<int32_t>{failure.admitted ? srid : 0} &&
                   out.report.row_statuses_final && out.report.failed_rows==1 &&
                   out.report.srid_min==(failure.admitted ? srid : INT32_MAX) &&
                   out.report.srid_max==(failure.admitted ? srid : INT32_MIN),"explicit typed failure and SRID bounds");
        }
    }
    std::cout<<"SRID pinned full-geometry controls PASS ("<<checks<<" flag combinations)\n";
}
// An EWKB Point carrying `srid` (its 32-bit word, so 4294967291 is -5).
std::vector<uint8_t> srid_point(bool little,uint32_t srid,double x,double y) {
    std::vector<uint8_t> out{uint8_t(little)};u32(out,0x20000001u,little);u32(out,srid,little);
    f64(out,x,little);f64(out,y,little);return out;
}
// CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID, against the SRIDs the pinned PostGIS's
// ST_SRID(ST_GeomFromWKB(bytea)) answers: a record keeps its root EWKB SRID,
// clamped (-5 -> 0, 1000000 -> 999001, 1000167 -> 999168,
// 2147483647 -> 999280), and a record without one is 0, whatever the
// caller's identity SRID; a geometry of one SRID carries it, one of no
// decoded record the caller's; records of different SRIDs fail
// CUGEO_GEOMETRY_CUDA_UNSUPPORTED after every row-level failure; EXPLICIT_SRID with it is
// CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
void record_srid(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    uint64_t version=7000,checks=0;
    const uint32_t record=CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID;
    for(uint32_t flags:{record,record|uint32_t(CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID),record|uint32_t(CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY)})
        for(int32_t caller:{0,3857}) for(bool host:{false,true}) {
            auto run=[&](const DeviceColumn& column,uint32_t kind) {
                ++checks;
                return host ? decode_host_outputs(context,column,kind,++version,flags,caller) :
                    decode_outputs(context,column,kind,stream,++version,flags,caller);
            };
            const std::string mode=" flags "+std::to_string(flags)+" caller "+std::to_string(caller)+
                (host ? " host" : " device");
            const struct { uint32_t word;int32_t srid; } labels[]={
                {4326,4326},{0,0},{4294967291u,0},{1000000,999001},{1000167,999168},{2147483647,999280}};
            for(const auto& label:labels) for(bool little:{false,true}) {
                DeviceColumn column({srid_point(little,label.word,1,2),{},srid_point(!little,label.word,NAN,NAN),
                                     srid_point(!little,label.word,NAN,1)},
                                    {true,false,true,true},3,stream);
                const auto out=run(column,CUGEO_GEOMETRY_CUDA_POINT);
                expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.identity.srid==label.srid &&
                       out.row_srid==std::vector<int32_t>({label.srid,0,label.srid,label.srid}) &&
                       out.row_status==std::vector<uint8_t>({uint8_t(little ? 1 : 2),0,uint8_t(little ? 2 : 1),
                                                          uint8_t(little ? 2 : 1)}) &&
                       out.report.srid_min==label.srid && out.report.srid_max==label.srid,
                       "record SRID "+std::to_string(label.word)+mode+": "+out.message);
            }
            // common.h RECORD_SRID labels retained WKB as well as normalized
            // Points; geometry_export.h EWKB writes that label on the root.
            for(bool little:{false,true}) for(bool carrier:{false,true}) {
                const auto wire=carrier ? collection(little,0x20000007u,{point(little,1,2)},true) :
                    srid_point(little,4326,1,2);
                DeviceColumn column({wire},{true},0,stream);
                const auto out=run(column,CUGEO_GEOMETRY_CUDA_ANY);
                expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.identity.srid==4326 &&
                       out.info.kind==(carrier ? CUGEO_GEOMETRY_CUDA_WKB : CUGEO_GEOMETRY_CUDA_POINT) &&
                       out.info.family_mask==(carrier ? CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION : CUGEO_GEOMETRY_CUDA_FAMILY_POINT) &&
                       out.info.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && out.info.rows==1 &&
                       out.row_srid==std::vector<int32_t>{4326} && out.report.srid_min==4326 &&
                       out.report.srid_max==4326 && out.report.failed_rows==0 && out.report.row_statuses_final,
                       "record SRID collection/Point metadata"+mode);
                auto* geometry=host ? decode_host(context,column,CUGEO_GEOMETRY_CUDA_ANY,++version,caller,flags) :
                    decode(context,column,CUGEO_GEOMETRY_CUDA_ANY,stream,++version,true,false,caller,flags);
                for(bool output_little:{false,true}) {
                    const auto expected=carrier ? collection(output_little,0x20000007u,
                        {point(output_little,1,2)},true) : srid_point(output_little,4326,1,2);
                    auto request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
                    request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;request.row_count=1;
                    request.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB |
                        (output_little ? 0u : uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN));
                    ArrowSchema schema{};ArrowDeviceArray array{};
                    auto exported=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
                    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
                    check(cugeo_geometry_cuda_geometry_export_arrow_device(context,geometry,&request,&schema,&array,
                                                             &exported,nullptr,&d),d);
                    std::vector<uint8_t> actual(exported.payload_bytes);int64_t offsets[2]{};
                    cuda(cudaMemcpy(actual.data(),array.array.buffers[2],actual.size(),cudaMemcpyDeviceToHost));
                    cuda(cudaMemcpy(offsets,array.array.buffers[1],sizeof(offsets),cudaMemcpyDeviceToHost));
                    const bool metadata=array.sync_event==nullptr && array.array.length==1 &&
                        array.array.null_count==0 && exported.rows==1 && exported.empty_count==0 &&
                        exported.null_count==0 && offsets[0]==0 && offsets[1]==int64_t(expected.size());
                    array.array.release(&array.array);schema.release(&schema);
                    expect(metadata && actual==expected,"record SRID collection/Point exact EWKB export"+mode);
                }
                cugeo_geometry_cuda_geometry_release(geometry);
            }
            DeviceColumn iso({point(true,1,2),point(false,3,4),{}},{true,true,false},0,stream);
            auto out=run(iso,CUGEO_GEOMETRY_CUDA_POINT);
            expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.identity.srid==0 &&
                   out.row_srid==std::vector<int32_t>({0,0,0}) && out.report.srid_min==0 && out.report.srid_max==0,
                   "record SRID of ISO rows"+mode);
            DeviceColumn nulls({{},{}},{false,false},0,stream);
            out=run(nulls,CUGEO_GEOMETRY_CUDA_POINT);
            expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.identity.srid==caller &&
                   out.report.srid_min==INT32_MAX && out.report.srid_max==INT32_MIN,"record SRID of NULL rows"+mode);
            DeviceColumn mixed({srid_point(true,4326,1,2),point(true,3,4),srid_point(false,3857,5,6),{}},
                               {true,true,true,false},0,stream);
            out=run(mixed,CUGEO_GEOMETRY_CUDA_POINT);
            expect(out.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   out.message.find("WKB rows carry different SRIDs (0 and 4326)")!=std::string::npos &&
                   out.row_srid==std::vector<int32_t>({4326,0,3857,0}) && out.report.row_statuses_final &&
                   out.report.failed_rows==0 && out.report.srid_min==0 && out.report.srid_max==4326,
                   "record SRID mixed rows"+mode+": "+out.message);
            // A GeometryCollection row publishes WKB storage that keeps each
            // record's root SRID bytes; the geometry carries the clamped SRID.
            for(const auto& label:labels) for(bool little:{false,true}) {
                DeviceColumn collections({srid_collection(little,label.word),{},srid_collection(!little,label.word)},
                                         {true,false,true},0,stream);
                out=run(collections,CUGEO_GEOMETRY_CUDA_ANY);
                expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.identity.srid==label.srid &&
                       out.row_srid==std::vector<int32_t>({label.srid,0,label.srid}) &&
                       out.report.srid_min==label.srid && out.report.srid_max==label.srid,
                       "record SRID "+std::to_string(label.word)+" GeometryCollection"+mode+": "+out.message);
            }
            DeviceColumn mixed_collections({srid_collection(true,4326),srid_collection(false,3857),{}},
                                           {true,true,false},0,stream);
            out=run(mixed_collections,CUGEO_GEOMETRY_CUDA_ANY);
            expect(out.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   out.message.find("WKB rows carry different SRIDs (3857 and 4326)")!=std::string::npos &&
                   out.row_srid==std::vector<int32_t>({4326,3857,0}) && out.report.failed_rows==0,
                   "record SRID mixed GeometryCollection rows"+mode+": "+out.message);
            auto truncated=srid_point(true,3857,1,2);truncated.resize(7);
            DeviceColumn failing({srid_point(true,4326,1,2),truncated,point(true,3,4)},{true,true,true},0,stream);
            out=run(failing,CUGEO_GEOMETRY_CUDA_POINT);
            expect(out.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && out.message.rfind("invalid WKB row 1:",0)==0 &&
                   out.report.failed_rows==1 && out.report.first_failure_row==1,
                   "record SRID row failure before mixed SRIDs"+mode+": "+out.message);
            const auto embedded=collection(true,0x20000004u,{ewkb_point(false,0x20000001u,1,2)},true);
            DeviceColumn member({embedded},{true},0,stream);
            out=run(member,CUGEO_GEOMETRY_CUDA_ANY);
            expect(out.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && out.row_status==std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID},
                   "record SRID keeps the embedded-SRID refusal"+mode);
            DeviceColumn one({srid_point(true,4326,1,2)},{true},0,stream);
            out=host ? decode_host_outputs(context,one,CUGEO_GEOMETRY_CUDA_POINT,++version,flags|CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID,caller) :
                decode_outputs(context,one,CUGEO_GEOMETRY_CUDA_POINT,stream,++version,flags|CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID,caller);
            expect(out.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && out.message.find("exclude each other")!=std::string::npos,
                   "record and explicit SRID refusal"+mode+": "+out.message);
        }
    DeviceColumn positive({srid_point(true,4326,1,2),srid_point(false,4326,NAN,NAN),{}},
                          {true,true,false},0,stream);
    for (bool host : {false,true}) {
        auto run=[&](uint32_t flags) {
            return host ? decode_host_outputs(context,positive,CUGEO_GEOMETRY_CUDA_POINT,++version,flags,0,CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) :
                decode_outputs(context,positive,CUGEO_GEOMETRY_CUDA_POINT,stream,++version,flags,0,0,CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
        };
        const auto kept=run(0);
        expect(kept.status==CUGEO_GEOMETRY_CUDA_SUCCESS && kept.info.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE &&
               kept.info.identity.srid==0 && kept.row_srid==std::vector<int32_t>({4326,4326,0}),
               "per-value positive labels keep an unconstrained identity");
        const auto invalid=run(record);
        expect(invalid.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !invalid.report.row_statuses_final,
               "record SRID with per-value mode is a descriptor error");
    }
    std::cout<<"record SRID PASS ("<<checks<<" decodes)\n";
}
// row_status and row_srid must not overlap the payload, offsets or validity
// (cugeo_geometry_cuda_cuda_wkb_column_desc): an output sharing one byte (one aligned word
// for row_srid) with an input at either end is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR with no
// geometry and no retained allocation; an output adjacent to it on either side
// is accepted and holds the documented per-row values.
void overlapping_outputs(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    const std::vector<std::vector<uint8_t>> records{point(true,1,2),point(false,3,4),{}};
    std::vector<uint8_t> payload;std::vector<int32_t> offsets{0};
    for(auto& r:records){payload.insert(payload.end(),r.begin(),r.end());offsets.push_back(int32_t(payload.size()));}
    const uint64_t rows=records.size();const uint8_t bitmap=0x3;
    const std::vector<uint8_t> want_status{CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL};
    const int32_t column_srid=identity(93).srid;
    const std::vector<int32_t> want_srid{column_srid,column_srid,0};
    // Inputs sit 256 bytes apart in one allocation, so an output adjacent to
    // one input never reaches another.
    struct Input { const char* name; uint64_t at,bytes; };
    const Input inputs[]={{"payload",256,payload.size()},{"offsets",512,offsets.size()*4},{"validity",768,1}};
    uint8_t* arena=nullptr;cuda(cudaMalloc(&arena,1024));
    cuda(cudaMemcpyAsync(arena+inputs[0].at,payload.data(),inputs[0].bytes,cudaMemcpyHostToDevice,stream));
    cuda(cudaMemcpyAsync(arena+inputs[1].at,offsets.data(),inputs[1].bytes,cudaMemcpyHostToDevice,stream));
    cuda(cudaMemcpyAsync(arena+inputs[2].at,&bitmap,1,cudaMemcpyHostToDevice,stream));
    cuda(cudaStreamSynchronize(stream));
    uint8_t* status=nullptr;int32_t* srid=nullptr;
    cuda(cudaMalloc(&status,rows));cuda(cudaMalloc(&srid,rows*4));
    uint64_t refused=0,accepted=0;
    for(unsigned output=0;output<2;++output) for(const auto& input:inputs) {
        const uint64_t width=output ? 4 : 1,bytes=rows*width,end=input.at+input.bytes;
        const struct { uint64_t start; bool overlaps; } placements[]={
            {(end-1)/width*width,true},{input.at+width-bytes,true},
            {(end+width-1)/width*width,false},{input.at-bytes,false}};
        for(const auto& p:placements) {
            const std::string what=std::string("overlap ")+(output ? "row_srid " : "row_status ")+input.name+" at "+
                                   std::to_string(p.start);
            cugeo_geometry_cuda_cuda_wkb_column_desc in=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
            in.kind=CUGEO_GEOMETRY_CUDA_ANY;in.rows=rows;
            in.payload=arena+inputs[0].at;in.payload_bytes=inputs[0].bytes;
            in.offsets=reinterpret_cast<const int32_t*>(arena+inputs[1].at);in.offsets_bytes=inputs[1].bytes;
            in.validity=arena+inputs[2].at;in.validity_bytes=inputs[2].bytes;
            in.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;in.identity=identity(93);in.producer_stream=stream;
            cugeo_geometry_cuda_context_cuda_identity(context,&in.cuda_context,&in.device_ordinal,nullptr);
            in.row_status=output ? status : arena+p.start;in.row_status_bytes=rows;
            in.row_srid=output ? reinterpret_cast<int32_t*>(arena+p.start) : srid;in.row_srid_bytes=rows*4;
            cugeo_geometry_cuda_geometry* out=nullptr;const auto before=owned_bytes(context);
            cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            const auto result=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&in,&out,nullptr,&d);
            if(p.overlaps) {
                expect(result==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!out,what+": status "+std::to_string(result)+" "+d.message);
                expect(owned_bytes(context)==before,what+": retained provider allocation");
                ++refused;continue;
            }
            expect(result==CUGEO_GEOMETRY_CUDA_SUCCESS&&out,what+": status "+std::to_string(result)+" "+d.message);
            cugeo_geometry_cuda_geometry_release(out);
            std::vector<uint8_t> h_status(rows);std::vector<int32_t> h_srid(rows);
            cuda(cudaMemcpy(h_status.data(),in.row_status,rows,cudaMemcpyDeviceToHost));
            cuda(cudaMemcpy(h_srid.data(),in.row_srid,rows*4,cudaMemcpyDeviceToHost));
            expect(h_status==want_status&&h_srid==want_srid,what+": per-row outputs");
            ++accepted;
        }
    }
    cuda(cudaFree(srid));cuda(cudaFree(status));cuda(cudaFree(arena));
    std::cout<<"overlapping WKB outputs PASS ("<<refused<<" refused, "<<accepted<<" adjacent accepted)\n";
}
// A zero-byte span shares no byte with any span. An all-NULL column's empty
// payload whose pointer lies inside an output, and a zero-row column's empty
// output whose pointer lies in the payload, offsets or validity, are accepted.
// A device decode that keeps its geometry, with the per-row outputs, report,
// stats and diagnostic.
struct Kept {
    cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;cugeo_geometry_cuda_diagnostic d{};cugeo_geometry_cuda_geometry* geometry=nullptr;
    std::vector<uint8_t> row_status;std::vector<int32_t> row_srid;
    cugeo_geometry_cuda_cuda_wkb_decode_report report{};cugeo_geometry_cuda_stats stats{};
    Kept()=default;Kept(const Kept&)=delete;Kept& operator=(const Kept&)=delete;
    ~Kept(){if(geometry)cugeo_geometry_cuda_geometry_release(geometry);}
};
void decode_kept(Kept& out,cugeo_geometry_cuda_context* context,const DeviceColumn& column,uint32_t kind,cudaStream_t stream,
                 uint64_t version,uint32_t flags,int32_t srid=0) {
    uint8_t* statuses=nullptr;int32_t* srids=nullptr;
    if(column.rows){cuda(cudaMalloc(&statuses,column.rows));cuda(cudaMalloc(&srids,column.rows*4));
        cuda(cudaMemsetAsync(statuses,0xcc,column.rows,stream));cuda(cudaMemsetAsync(srids,0xcc,column.rows*4,stream));}
    cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    input.kind=kind;input.flags=flags;input.rows=column.rows;input.payload_bytes=column.payload_bytes;input.payload=column.payload;
    input.offsets=column.offsets;input.offsets_bytes=(column.rows+1)*sizeof(int32_t);
    input.validity=column.validity;input.validity_bytes=column.validity_bytes;input.validity_bit_offset=column.bit_offset;
    input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;input.identity=identity(version);input.identity.srid=srid;
    input.producer_stream=stream;
    input.row_status=statuses;input.row_status_bytes=statuses ? column.rows : 0;
    input.row_srid=srids;input.row_srid_bytes=srids ? column.rows*4 : 0;
    out.report=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);input.report=&out.report;
    out.d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);out.stats=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    check(cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,&out.d),out.d);
    const auto before=owned_bytes(context);
    out.status=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&out.geometry,&out.stats,&out.d);
    expect((out.status==CUGEO_GEOMETRY_CUDA_SUCCESS)==(out.geometry!=nullptr),"decode output/status agreement");
    if(!out.geometry) expect(owned_bytes(context)==before,"rejected WKB decode retained provider allocation");
    out.row_status.resize(column.rows);out.row_srid.resize(column.rows);
    if(column.rows){
        cuda(cudaStreamSynchronize(stream));
        cuda(cudaMemcpy(out.row_status.data(),statuses,column.rows,cudaMemcpyDeviceToHost));
        cuda(cudaMemcpy(out.row_srid.data(),srids,column.rows*4,cudaMemcpyDeviceToHost));
        cudaFree(statuses);cudaFree(srids);
    }
}
// The geometry, its info, the report's column facts and row_srid of two
// decodes are equal.
void expect_same_decode(cugeo_geometry_cuda_context* context,cudaStream_t stream,const Kept& got,const Kept& want,const std::string& what) {
    expect(got.geometry && want.geometry,what+": both decodes succeed");
    cugeo_geometry_cuda_geometry_info a=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info),b=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context,got.geometry,&a,&d),d);check(cugeo_geometry_cuda_geometry_get_info(context,want.geometry,&b,&d),d);
    expect(a.kind==b.kind && a.family_mask==b.family_mask && a.axes_mask==b.axes_mask && a.rows==b.rows &&
           a.parts==b.parts && a.rings==b.rings && a.vertices==b.vertices && a.empty_parts==b.empty_parts &&
           a.identity.srid==b.identity.srid,
           what+": info: family "+std::to_string(a.family_mask)+" want "+std::to_string(b.family_mask)+", axes "+
           std::to_string(a.axes_mask)+" want "+std::to_string(b.axes_mask)+", vertices "+std::to_string(a.vertices)+
           " want "+std::to_string(b.vertices));
    expect(spans_of(got.geometry,stream)==spans_of(want.geometry,stream),what+": storage spans");
    const auto& r=got.report;const auto& w=want.report;
    expect(r.family_mask==w.family_mask && r.axes_mask==w.axes_mask &&
               r.nonempty_multipolygon==w.nonempty_multipolygon && r.srid_min==w.srid_min &&
           r.srid_max==w.srid_max && r.first_point_row==w.first_point_row && r.first_region_row==w.first_region_row,
           what+": report facts");
    expect(got.row_srid==want.row_srid,what+": row_srid");
}
std::vector<uint8_t> truncated(std::vector<uint8_t> record,size_t bytes) { record.resize(bytes);return record; }
void multipolygon_report(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    const auto empty=polygon(false,{});
    const auto full=polygon(true,{0,0,2,0,2,2,0,0});
    const auto occupied=multipolygon(true,{empty,full,empty});
    const auto vacant=multipolygon(false,{empty,empty});
    for (auto kind:{CUGEO_GEOMETRY_CUDA_ANY,CUGEO_GEOMETRY_CUDA_REGION}) for (auto present:{false,true}) {
        DeviceColumn source({full,vacant,occupied},{true,true,present},3,stream);
        const auto device=decode_outputs(context,source,kind,stream,5000);
        const auto host=decode_host_outputs(context,source,kind,5001,0,0);
        expect(device.status==CUGEO_GEOMETRY_CUDA_SUCCESS && host.status==CUGEO_GEOMETRY_CUDA_SUCCESS &&
                   device.report.nonempty_multipolygon==uint32_t(present) &&
                   host.report.nonempty_multipolygon==uint32_t(present),
               "MultiPolygon occupancy ignores Polygon vertices, EMPTY members and masked records");
    }
    DeviceColumn rejected({multipolygon(true,{polygon(true,{0,0,2,0,2,2,0,1})}),vacant},
                          {true,true},0,stream);
    const auto strict=decode_outputs(context,rejected,CUGEO_GEOMETRY_CUDA_REGION,stream,5002);
    const auto admitted=decode_outputs(context,rejected,CUGEO_GEOMETRY_CUDA_REGION,stream,5003,CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED);
    expect(strict.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && strict.report.nonempty_multipolygon==1 &&
               admitted.status==CUGEO_GEOMETRY_CUDA_SUCCESS && admitted.report.nonempty_multipolygon==0,
           "rejected MultiPolygon occupancy is recomputed over admitted rows");
}

// CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED. The oracle of each admitted decode is the decode,
// without the flag, of the same records with the rejected rows' validity
// cleared: the geometry, its info and the report's facts must equal it. The
// rejected rows include ones the structural scan rejects (truncated, invalid
// byte order, invalid hex) and ones the decode passes reject after the scan
// admitted their family and dimension (an unclosed Polygon Z ring and a
// LineString with a non-finite ordinate), the only rows of their family or
// dimension, so a fact that counted them would differ.
void admit_rejected(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    const std::vector<double> square={0,0,2,0,2,2,0,2,0,0},far_square={5,5,6,5,6,6,5,6,5,5};
    std::vector<uint8_t> bad_order=polygon(true,square);bad_order[0]=2;
    const std::vector<std::vector<uint8_t>> region_records{
        polygon(true,square),polygon_as(true,1003,{0,0,3,0,3,3,0,3,0,1}),{},
        truncated(polygon(true,square),20),multipolygon(true,{polygon(true,far_square)}),
        linestring(true,2,{0,0,NAN,1}),bad_order};
    const std::vector<bool> region_valid{true,true,false,true,true,true,true},
        region_kept{true,false,false,false,true,false,false};
    const std::vector<uint8_t> region_statuses{CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED,
        CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL,CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,
        CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE,CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER};
    std::vector<std::vector<uint8_t>> any_records=region_records;any_records.push_back(point(false,7,7));
    std::vector<bool> any_valid=region_valid,any_kept=region_kept;any_valid.push_back(true);any_kept.push_back(true);
    std::vector<uint8_t> any_statuses=region_statuses;any_statuses.push_back(CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN);
    const std::vector<std::vector<uint8_t>> point_records{
        point(true,1,1),truncated(point(true,1,1),13),{},point(true,NAN,1),point(false,2,2),
        dimensional_point(true,1001,INFINITY,1,3)};
    // A Point-layout row keeps a NaN or infinite X or Y (nonfinite_points).
    const std::vector<bool> point_valid{true,true,false,true,true,true},point_kept{true,false,false,true,true,true};
    const std::vector<uint8_t> point_statuses{CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL,
        CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN};
    const char* hex_valid_point="0101000000000000000000F03F0000000000000040";
    const std::vector<std::vector<uint8_t>> hex_records{
        std::vector<uint8_t>(hex_valid_point,hex_valid_point+std::strlen(hex_valid_point)),
        std::vector<uint8_t>{'0','1','0'},{}};
    struct Column {
        const char* name;uint32_t kind;uint32_t flags;const std::vector<std::vector<uint8_t>>* records;
        const std::vector<bool>* valid;const std::vector<bool>* kept;std::vector<uint8_t> statuses;uint64_t admitted;
    };
    const std::vector<bool> hex_valid{true,true,false},hex_kept{true,false,false};
    const Column columns[]={
        {"region",CUGEO_GEOMETRY_CUDA_REGION,0,&region_records,&region_valid,&region_kept,region_statuses,4},
        {"region under CUGEO_GEOMETRY_CUDA_ANY",CUGEO_GEOMETRY_CUDA_ANY,0,&region_records,&region_valid,&region_kept,region_statuses,4},
        {"mixed CUGEO_GEOMETRY_CUDA_ANY",CUGEO_GEOMETRY_CUDA_ANY,0,&any_records,&any_valid,&any_kept,any_statuses,4},
        {"point",CUGEO_GEOMETRY_CUDA_POINT,0,&point_records,&point_valid,&point_kept,point_statuses,1},
        {"hex point",CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX,&hex_records,&hex_valid,&hex_kept,
         {CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX,CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL},1}};
    uint64_t version=4000;
    for(const auto& column:columns) {
        const std::string what=std::string("admitted ")+column.name;
        DeviceColumn source(*column.records,*column.valid,3,stream);
        DeviceColumn cleared(*column.records,*column.kept,3,stream);
        Kept failed,admitted,oracle;
        decode_kept(failed,context,source,column.kind,stream,version++,column.flags);
        expect(failed.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && failed.report.failed_rows==column.admitted,
               what+": without the flag the decode fails: "+std::to_string(failed.status)+" "+failed.d.message);
        decode_kept(admitted,context,source,column.kind,stream,version++,column.flags|CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED);
        expect(admitted.status==CUGEO_GEOMETRY_CUDA_SUCCESS && admitted.d.status==CUGEO_GEOMETRY_CUDA_SUCCESS,
               what+": status "+std::to_string(admitted.status)+" "+admitted.d.message);
        expect(std::string(admitted.d.message)==failed.d.message,
               what+": diagnostic "+admitted.d.message+", want "+failed.d.message);
        expect(admitted.row_status==column.statuses,what+": row_status");
        expect(admitted.report.row_statuses_final==1 && admitted.report.failed_rows==column.admitted &&
               admitted.report.first_failure_row==failed.report.first_failure_row &&
               admitted.report.first_failure_status==failed.report.first_failure_status,what+": report rejections");
        decode_kept(oracle,context,cleared,column.kind,stream,version++,column.flags);
        expect(oracle.status==CUGEO_GEOMETRY_CUDA_SUCCESS,what+": oracle "+oracle.d.message);
        expect_same_decode(context,stream,admitted,oracle,what);
        if(!column.flags) {
            const auto host=decode_host_outputs(context,source,column.kind,version++,CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED,0);
            expect(host.status==CUGEO_GEOMETRY_CUDA_SUCCESS && host.row_status==column.statuses && host.message==failed.d.message &&
                   host.report.failed_rows==column.admitted && host.info.family_mask==oracle.report.family_mask,
                   what+": host decode "+std::to_string(host.status)+" "+host.message);
        }
    }
    // Capability and CRS rejections still fail, with what the decode of the
    // column with the malformed rows' validity cleared fails with.
    struct Failing {
        const char* name;uint32_t kind;int32_t srid;std::vector<std::vector<uint8_t>> records;std::vector<bool> kept;
        cugeo_geometry_cuda_status status;const char* message;
    };
    const Failing failing[]={
        {"GeometryCollection",CUGEO_GEOMETRY_CUDA_REGION,0,
         {truncated(polygon(true,square),20),polygon(true,square),collection(true,7,{point(true,1,1)})},
         {false,true,true},CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"invalid WKB row 2: unsupported geometry family GeometryCollection"},
        {"family not requested",CUGEO_GEOMETRY_CUDA_POINT,0,{truncated(point(true,1,1),13),polygon(true,square),point(true,1,1)},
         {false,true,true},CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"invalid WKB row 1: unsupported geometry family Polygon"},
        {"SRID mismatch",CUGEO_GEOMETRY_CUDA_POINT,4326,{truncated(point(true,1,1),13),point(true,1,1),ewkb(point(true,2,2),3857)},
         {false,true,true},CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"invalid WKB row 2: EWKB SRID differs from the column SRID"}};
    for(const auto& column:failing) {
        const std::string what=std::string("admitted with ")+column.name;
        DeviceColumn source(column.records,std::vector<bool>(column.records.size(),true),0,stream);
        DeviceColumn cleared(column.records,column.kept,0,stream);
        Kept admitted,oracle,failed;
        decode_kept(failed,context,source,column.kind,stream,version++,0,column.srid);
        expect(failed.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,what+": without the flag row 0 fails first");
        decode_kept(admitted,context,source,column.kind,stream,version++,CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED,column.srid);
        decode_kept(oracle,context,cleared,column.kind,stream,version++,0,column.srid);
        expect(admitted.status==column.status && std::string(admitted.d.message)==column.message &&
               admitted.status==oracle.status && std::string(admitted.d.message)==oracle.d.message,
               what+": "+std::to_string(admitted.status)+" "+admitted.d.message);
        expect(admitted.report.row_statuses_final==1 && admitted.report.failed_rows==oracle.report.failed_rows &&
               admitted.report.first_failure_row==oracle.report.first_failure_row &&
               admitted.report.first_failure_status==oracle.report.first_failure_status &&
               admitted.report.first_failure_family==oracle.report.first_failure_family &&
               admitted.report.family_mask==oracle.report.family_mask,what+": report");
        expect(admitted.row_status==failed.row_status && admitted.row_status[0]==CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,
               what+": row_status names every row's own failure");
    }
    // Under CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID a malformed record is no decoded record: its
    // SRID neither labels the geometry nor makes the column's SRIDs differ,
    // and SRIDs that differ among the other rows fail as the column with the
    // malformed rows' validity cleared fails.
    {
        const uint32_t flags=CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID|CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED;
        // The scan rejects a truncated record; region decode rejects a
        // non-finite ordinate after the scan read its SRID.
        const auto malformed=truncated(ewkb(linestring(true,2,{3,4,5,6}),3857),13);
        const std::vector<std::vector<uint8_t>> one_records{
            ewkb(linestring(true,2,{1,2,3,4}),4326),malformed,
            ewkb(linestring(true,2,{NAN,1,3,4}),3857),ewkb(linestring(false,2,{5,6,7,8}),4326)};
        DeviceColumn one(one_records,{true,true,true,true},0,stream);
        DeviceColumn one_cleared(one_records,{true,false,false,true},0,stream);
        Kept admitted,oracle;
        decode_kept(admitted,context,one,CUGEO_GEOMETRY_CUDA_REGION,stream,version++,flags);
        decode_kept(oracle,context,one_cleared,CUGEO_GEOMETRY_CUDA_REGION,stream,version++,CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID);
        expect(admitted.status==CUGEO_GEOMETRY_CUDA_SUCCESS && admitted.report.failed_rows==2 &&
               admitted.row_status[1]==CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED &&
               admitted.row_status[2]==CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE && admitted.report.srid_min==4326 &&
               admitted.report.srid_max==4326,
               "admitted record SRIDs: "+std::to_string(admitted.status)+" "+admitted.d.message);
        expect_same_decode(context,stream,admitted,oracle,"admitted record SRIDs");
        const std::vector<std::vector<uint8_t>> records{malformed,ewkb(linestring(true,2,{1,2,3,4}),4326),
                                                    ewkb(linestring(true,2,{5,6,7,8}),3857)};
        DeviceColumn mixed(records,{true,true,true},0,stream);
        DeviceColumn mixed_cleared(records,{false,true,true},0,stream);
        Kept refused,refused_oracle;
        decode_kept(refused,context,mixed,CUGEO_GEOMETRY_CUDA_REGION,stream,version++,flags);
        decode_kept(refused_oracle,context,mixed_cleared,CUGEO_GEOMETRY_CUDA_REGION,stream,version++,CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID);
        expect(refused.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               std::string(refused.d.message)=="WKB rows carry different SRIDs (3857 and 4326)" &&
               refused_oracle.status==refused.status && std::string(refused_oracle.d.message)==refused.d.message,
               "admitted mixed record SRIDs: "+std::to_string(refused.status)+" "+refused.d.message);
        expect(refused.report.row_statuses_final==1 && refused.report.failed_rows==refused_oracle.report.failed_rows &&
               refused.report.first_failure_row==refused_oracle.report.first_failure_row &&
               refused.report.srid_min==refused_oracle.report.srid_min &&
               refused.report.srid_max==refused_oracle.report.srid_max &&
               refused.row_status[0]==CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,"admitted mixed record SRIDs: report");
    }
    // A column without a rejected row decodes once, with the same work and
    // the same geometry with or without the flag.
    {
        DeviceColumn clean({polygon(true,square),{},multipolygon(false,{polygon(false,far_square)})},{true,false,true},0,stream);
        Kept plain,flagged;
        decode_kept(plain,context,clean,CUGEO_GEOMETRY_CUDA_REGION,stream,version++,0);
        decode_kept(flagged,context,clean,CUGEO_GEOMETRY_CUDA_REGION,stream,version++,CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED);
        expect(plain.status==CUGEO_GEOMETRY_CUDA_SUCCESS && flagged.status==CUGEO_GEOMETRY_CUDA_SUCCESS && !flagged.d.message[0] &&
               flagged.report.failed_rows==0,"clean column under the flag");
        expect_same_decode(context,stream,flagged,plain,"clean column under the flag");
        expect(flagged.stats.kernel_launches==plain.stats.kernel_launches &&
               flagged.stats.primitive_calls==plain.stats.primitive_calls &&
               flagged.stats.d2h_bytes==plain.stats.d2h_bytes && flagged.stats.scalar_reads==plain.stats.scalar_reads &&
               flagged.stats.scratch_bytes==plain.stats.scratch_bytes,"clean column under the flag: same work");
    }
    std::cout<<"admitted WKB rejections PASS\n";
}
void empty_spans(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    uint8_t* arena=nullptr;cuda(cudaMalloc(&arena,1024));
    cuda(cudaMemsetAsync(arena,0,1024,stream));cuda(cudaStreamSynchronize(stream));
    uint8_t* status=nullptr;int32_t* srid=nullptr;
    const auto run=[&](const std::string& what,uint64_t rows,const uint8_t* payload,uint64_t payload_bytes,
                       uint64_t offsets_bytes,uint64_t validity_bytes,unsigned output,uint8_t* span) {
        status=nullptr;srid=nullptr;
        if(rows){cuda(cudaMalloc(&status,rows));cuda(cudaMalloc(&srid,rows*4));}
        cugeo_geometry_cuda_cuda_wkb_column_desc in=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
        in.kind=CUGEO_GEOMETRY_CUDA_ANY;in.rows=rows;
        in.payload=payload;in.payload_bytes=payload_bytes;
        in.offsets=reinterpret_cast<const int32_t*>(arena+512);in.offsets_bytes=offsets_bytes;
        in.validity=arena+768;in.validity_bytes=validity_bytes;
        in.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;in.identity=identity(93);in.producer_stream=stream;
        cugeo_geometry_cuda_context_cuda_identity(context,&in.cuda_context,&in.device_ordinal,nullptr);
        in.row_status=output ? status : span;in.row_status_bytes=rows;
        in.row_srid=output ? reinterpret_cast<int32_t*>(span) : srid;in.row_srid_bytes=rows*4;
        cugeo_geometry_cuda_geometry* out=nullptr;cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto result=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&in,&out,nullptr,&d);
        expect(result==CUGEO_GEOMETRY_CUDA_SUCCESS&&out,what+": status "+std::to_string(result)+" "+d.message);
        cugeo_geometry_cuda_geometry_release(out);
        if(rows){
            std::vector<uint8_t> h_status(rows);std::vector<int32_t> h_srid(rows);
            cuda(cudaMemcpy(h_status.data(),in.row_status,rows,cudaMemcpyDeviceToHost));
            cuda(cudaMemcpy(h_srid.data(),in.row_srid,rows*4,cudaMemcpyDeviceToHost));
            expect(h_status==std::vector<uint8_t>(rows,CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL)&&h_srid==std::vector<int32_t>(rows,0),
                   what+": per-row outputs");
        }
        cuda(cudaFree(srid));cuda(cudaFree(status));
    };
    const char* names[]={"row_status","row_srid"};
    for(unsigned output=0;output<2;++output)
        run(std::string("empty payload inside ")+names[output],3,arena+1,0,16,1,output,arena);
    struct Input { const char* name; uint64_t at,bytes; };
    const Input inputs[]={{"payload",256,16},{"offsets",512,4},{"validity",768,8}};
    for(unsigned output=0;output<2;++output) for(const auto& input:inputs)
        for(const uint64_t at:{input.at,input.at+(output ? 4 : 1)}) {
            if(at>=input.at+input.bytes) continue;
            run(std::string("empty ")+names[output]+" inside "+input.name+" at "+std::to_string(at),0,arena+256,16,4,8,
                output,arena+at);
        }
    cuda(cudaFree(arena));
    std::cout<<"empty WKB spans PASS\n";
}
}
void nonfinite_points(cugeo_geometry_cuda_context* context,cudaStream_t stream) {
    const double inf=INFINITY,nan=std::nan("");
    const std::vector<std::vector<uint8_t>> records={
        point(true,inf,1),point(false,-inf,1),point(true,nan,1),point(false,1,nan),
        dimensional_point(true,1001,1,inf,2),dimensional_point(true,1001,nan,nan,inf),
        dimensional_point(false,3001,nan,nan,nan,1),point(true,nan,nan)};
    const std::vector<uint8_t> states={CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                       CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_EMPTY};
    const std::vector<std::vector<double>> xyzm={{inf,1,0,0},{-inf,1,0,0},{nan,1,0,0},{1,nan,0,0},{1,inf,2,0},
                                                 {0,0,0,0},{0,0,0,0},{0,0,0,0}};
    for (const uint32_t kind : {uint32_t(CUGEO_GEOMETRY_CUDA_POINT),uint32_t(CUGEO_GEOMETRY_CUDA_ANY)}) {
        DeviceColumn column(records,std::vector<bool>(records.size(),true),0,stream);
        auto* decoded=decode(context,column,kind,stream,70+kind,false);
        const auto spans=spans_of(decoded,stream);
        cugeo_geometry_cuda_geometry_release(decoded);
        expect(spans[1]==states,"non-finite Point states, kind "+std::to_string(kind));
        for (size_t row=0;row<records.size();++row) {
            if (states[row]!=CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            expect(std::memcmp(spans[0].data()+32*row,xyzm[row].data(),row==4 ? 24 : 16)==0,
                   "non-finite Point "+std::to_string(row)+" keeps its ordinates, kind "+std::to_string(kind));
        }
    }
}
int main(int argc,char** argv){
    const bool admit_only=argc>1 && std::string(argv[1])=="--admit";
    try {
        cuda(cudaSetDevice(0));cugeo_geometry_cuda_context_options options=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;options.owned_device_bytes=512ull<<20;
        options.host_output_bytes=16ull<<20;options.output_rows=1024;options.point_tile=128;options.work_per_launch=1024;
        cugeo_geometry_cuda_context* context=nullptr;cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&d),d);
        cudaStream_t stream=nullptr;cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        multipolygon_report(context,stream);
        if(admit_only){
            admit_rejected(context,stream);
            cuda(cudaStreamDestroy(stream));cugeo_geometry_cuda_context_release(context);return 0;
        }
        const std::vector<double> square={0,0,2,0,2,2,0,2,0,0};
        cugeo_geometry_cuda_geometry *points=nullptr,*one_region=nullptr;
        {
            DeviceColumn source({point(true,1,1),point(false,10,10),point(false,NAN,NAN),{}},{true,true,true,false},2,stream,7,11);
            points=decode(context,source,CUGEO_GEOMETRY_CUDA_POINT,stream,1);
        }
        {
            DeviceColumn source({polygon(false,square)},{true},0,stream);one_region=decode(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,10,false);
        }
        expect_info(context,points,CUGEO_GEOMETRY_CUDA_POINT,4,0,0,4,CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
        expect_pairing(context,points,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,4,{1,0,0,0},{1,1,1,0});

        cugeo_geometry_cuda_geometry* dimensional_points=nullptr;
        {
            DeviceColumn source({
                dimensional_point(true,1001,1,1,101),
                dimensional_point(false,1001,10,10,102),
                dimensional_point(true,2001,1,1,201),
                dimensional_point(false,2001,10,10,202),
                dimensional_point(true,3001,1,1,301,401),
                dimensional_point(false,3001,10,10,302,402),
                dimensional_point(true,1001,1,1,INFINITY),
                dimensional_point(true,3001,NAN,NAN,NAN,NAN),
                {}},
                {true,true,true,true,true,true,true,true,false},0,stream);
            dimensional_points=decode(context,source,CUGEO_GEOMETRY_CUDA_POINT,stream,2);
        }
        expect_info(context,dimensional_points,CUGEO_GEOMETRY_CUDA_POINT,9,0,0,9,CUGEO_GEOMETRY_CUDA_FAMILY_POINT,0xf);
        expect_pairing(context,dimensional_points,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,9,
                       {1,0,1,0,1,0,1,0,0},{1,1,1,1,1,1,1,1,0});

        cugeo_geometry_cuda_geometry *one_point=nullptr,*regions=nullptr;
        {DeviceColumn source({point(true,1,1)},{true},0,stream);one_point=decode(context,source,CUGEO_GEOMETRY_CUDA_POINT,stream,20,false);}
        const auto far=polygon(false,{10,10,12,10,12,12,10,12,10,10});
        const auto mixed=multipolygon(true,{far,polygon(true,square)});
        {
            DeviceColumn source({polygon(true,{}),{},polygon(false,square),mixed},{true,false,true,true},1,stream);
            regions=decode(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,30);
        }
        expect_info(context,regions,CUGEO_GEOMETRY_CUDA_REGION,4,3,3,15,CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON);
        expect_pairing(context,one_point,regions,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,4,{0,0,1,1},{1,0,1,1});

        cugeo_geometry_cuda_geometry* mixed_regions=nullptr;
        {
            DeviceColumn source({
                linestring(true,2,{0,0,2,2}),linestring(false,2,{}),
                linestring(false,1002,{0,0,2,2},INFINITY),
                linestring(true,2002,{0,2,2,0}),
                linestring(false,3002,{1,-1,1,3}),{},
                polygon(true,square),mixed},
                {true,true,true,true,true,false,true,true},3,stream,5,9);
            mixed_regions=decode(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,31);
        }
        expect_info(context,mixed_regions,CUGEO_GEOMETRY_CUDA_REGION,8,7,7,23,
                    CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING|CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|
                    CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,0xf);
        {
            cugeo_geometry_cuda_pairing_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
            request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT;request.pair_count=8;
            cugeo_geometry_cuda_result* result=nullptr;cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            expect(cugeo_geometry_cuda_evaluate_pairing(context,one_point,mixed_regions,&request,&result,nullptr,
                                          &diagnostic)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !result,
                   "mixed lineal region escaped point-region family admission");
        }

        // Polygon/MultiPolygon Z, M and ZM (ISO and EWKB, with and without
        // SRID, both byte orders) keep their ordinates; predicates use XY.
        {
            const std::vector<double> far_square={10,10,12,10,12,12,10,12,10,10};
            const std::vector<std::vector<uint8_t>> records{
                polygon_as(true,1003,square),polygon_as(false,2003,square),polygon_as(true,3003,square),
                polygon_as(false,0x80000003u,square),polygon_as(true,0x20000003u,square,true),
                polygon_as(false,0xe0000003u,square,true),
                collection(true,1006,{polygon_as(false,1003,far_square),polygon_as(true,1003,square)}),
                collection(false,0xa0000006u,{polygon_as(true,0x80000003u,far_square),polygon_as(false,0x80000003u,square)},true),
                polygon_as(true,3003,{}),collection(true,0x60000006u,{},true)};
            DeviceColumn source(records,std::vector<bool>(records.size(),true),0,stream);
            auto* dimensional_regions=decode(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,34,true,false,4326);
            expect_info(context,dimensional_regions,CUGEO_GEOMETRY_CUDA_REGION,10,10,10,50,
                        CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,0xf);
            // The EWKB rows carry SRID 4326, so the column (and its operand) is 4326.
            DeviceColumn point_source({point(true,1,1)},{true},0,stream);
            auto* point_4326=decode(context,point_source,CUGEO_GEOMETRY_CUDA_POINT,stream,36,false,false,4326);
            expect_pairing(context,point_4326,dimensional_regions,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,10,
                           {1,1,1,1,1,1,1,1,0,0},{1,1,1,1,1,1,1,1,1,1});
            cugeo_geometry_cuda_geometry_release(point_4326);cugeo_geometry_cuda_geometry_release(dimensional_regions);
        }
        // EWKB Points (SRID, Z, M, ZM) and an EWKB LineString with SRID.
        {
            DeviceColumn source({ewkb_point(true,0x20000001u,1,1),ewkb_point(false,0x80000001u,1,1),
                                 ewkb_point(true,0x40000001u,10,10),ewkb_point(false,0xe0000001u,1,1)},
                                {true,true,true,true},0,stream);
            auto* ewkb_points=decode(context,source,CUGEO_GEOMETRY_CUDA_POINT,stream,4);
            expect_info(context,ewkb_points,CUGEO_GEOMETRY_CUDA_POINT,4,0,0,4,CUGEO_GEOMETRY_CUDA_FAMILY_POINT,0xf);
            expect_pairing(context,ewkb_points,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,4,{1,1,0,1},{1,1,1,1});
            cugeo_geometry_cuda_geometry_release(ewkb_points);
            auto line=linestring(true,2,{0,0,2,2});line[4]=0x20;line.insert(line.begin()+5,{0xe6,0x10,0,0});
            DeviceColumn lines({line},{true},0,stream);
            auto* ewkb_lines=decode(context,lines,CUGEO_GEOMETRY_CUDA_REGION,stream,35,true,false,4326);
            expect_info(context,ewkb_lines,CUGEO_GEOMETRY_CUDA_REGION,1,1,1,2,CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING);
            cugeo_geometry_cuda_geometry_release(ewkb_lines);
        }
        {
            DeviceColumn source({}, {}, 0, stream);auto* empty=decode(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,40);
            expect_info(context,empty,CUGEO_GEOMETRY_CUDA_REGION,0,0,0,0,CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON);cugeo_geometry_cuda_geometry_release(empty);
        }

        auto bad_order=polygon(true,square);bad_order[0]=2;invalid_case(context,stream,bad_order,"byte order");
        invalid_case(context,stream,polygon(true,{0,0,2,0,2,2,0,2,1,1}),"ring");
        auto truncated=polygon(true,square);truncated.pop_back();invalid_case(context,stream,truncated,"truncated");
        auto trailing=polygon(true,square);trailing.push_back(0);invalid_case(context,stream,trailing,"trailing");
        invalid_case(context,stream,multipolygon(true,{point(true,1,1)}),"embedded family");
        invalid_case(context,stream,polygon(true,{0,0,INFINITY,0,2,2,0,2,0,0}),"coordinate");
        // An EWKB flag promises an SRID or ordinates the record lacks.
        for (uint8_t flags : {uint8_t{0x20},uint8_t{0x40},uint8_t{0x80},uint8_t{0xc0}}) {
            auto flagged=point(true,1,1);flagged[4]=flags;
            invalid_case(context,stream,flagged,"truncated",CUGEO_GEOMETRY_CUDA_POINT);
        }
        // Flag bits over a word that is no geometry type stay rejected.
        {auto flagged=point(true,1,1);flagged[1]=9;flagged[4]=0x80;
         invalid_case(context,stream,flagged,"unsupported WKB geometry type",CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);}
        // EWKB flags over an ISO dimension code state the dimension twice.
        {auto flagged=dimensional_point(true,1001,1,1,2);flagged[4]=0x80;
         invalid_case(context,stream,flagged,"unsupported dimensional or EWKB type",CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);}
        auto truncated_dimensional=dimensional_point(true,1001,1,1,2);truncated_dimensional.pop_back();
        invalid_case(context,stream,truncated_dimensional,"truncated",CUGEO_GEOMETRY_CUDA_POINT);
        auto trailing_dimensional=dimensional_point(false,3001,1,1,2,3);trailing_dimensional.push_back(0);
        invalid_case(context,stream,trailing_dimensional,"trailing",CUGEO_GEOMETRY_CUDA_POINT);
        invalid_case(context,stream,dimensional_point(true,1001,1,1,2),"unsupported geometry family Point",CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        // A family outside the requested kind is unsupported (MultiPoint and
        // MultiLineString decode only in the region layout).
        const auto multipoint=collection(true,4,{point(true,1,1),point(true,2,2)});
        invalid_case(context,stream,multipoint,"unsupported geometry family MultiPoint",CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        invalid_case(context,stream,collection(false,5,{linestring(false,2,{0,0,1,1})}),
                     "unsupported geometry family MultiLineString",CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        invalid_case(context,stream,collection(false,7,{}),"unsupported geometry family GeometryCollection",
                     CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        invalid_case(context,stream,collection(true,3007,{}),"unsupported geometry family GeometryCollection",
                     CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        // The diagnostic names the observed family of a well-formed record
        // outside the requested layout (a Polygon or LineString under Point,
        // a Point under Region).
        invalid_case(context,stream,polygon_as(true,3,square),"invalid WKB row 0: unsupported geometry family Polygon",
                     CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        invalid_case(context,stream,linestring(false,2,{0,0,1,1}),"unsupported geometry family LineString",
                     CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        invalid_case(context,stream,point(true,1,1),"unsupported geometry family Point",CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        invalid_case(context,stream,collection(true,0x20000007u,{point(true,1,1)},true),
                     "unsupported geometry family GeometryCollection",CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        // A multi member must repeat its parent's dimensions and carry no SRID.
        invalid_case(context,stream,collection(true,1006,{polygon_as(true,3,square)}),"embedded dimension mismatch");
        invalid_case(context,stream,collection(true,0xa0000006u,{polygon_as(true,0xa0000003u,square,true)},true),
                     "embedded EWKB SRID",CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        invalid_case(context,stream,collection(true,4,{linestring(true,2,{0,0,1,1})}),"embedded family mismatch");
        invalid_case(context,stream,linestring(true,2,{1,1}),"ring");
        invalid_case(context,stream,linestring(false,2,{0,0,INFINITY,1}),"coordinate");
        auto truncated_line=linestring(true,3002,{0,0,1,1});truncated_line.pop_back();
        invalid_case(context,stream,truncated_line,"truncated");
        // Without its promised SRID the count and coordinates misalign.
        auto ewkb_line=linestring(true,2,{0,0,1,1});ewkb_line[4]=0x20;
        invalid_case(context,stream,ewkb_line,"trailing");
        invalid_offsets(context,stream,-1,0);invalid_offsets(context,stream,8,4);invalid_offsets(context,stream,0,INT32_MAX);
        // Int64 (Arrow LargeBinary / libcudf large-string) offsets decode identically.
        {
            DeviceColumn source({
                linestring(true,2,{0,0,2,2}),linestring(false,2,{}),
                linestring(false,1002,{0,0,2,2},INFINITY),
                linestring(true,2002,{0,2,2,0}),
                linestring(false,3002,{1,-1,1,3}),{},
                polygon(true,square),mixed},
                {true,true,true,true,true,false,true,true},3,stream,5,9);
            auto* wide=decode(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,32,true,true);
            expect_info(context,wide,CUGEO_GEOMETRY_CUDA_REGION,8,7,7,23,CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING|CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,0xf);
            cugeo_geometry_cuda_geometry_release(wide);
            DeviceColumn region_source({polygon(true,{}),{},polygon(false,square),mixed},{true,false,true,true},1,stream);
            auto* wide_regions=decode(context,region_source,CUGEO_GEOMETRY_CUDA_REGION,stream,33,true,true);
            expect_info(context,wide_regions,CUGEO_GEOMETRY_CUDA_REGION,4,3,3,15,CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON);
            expect_pairing(context,one_point,wide_regions,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,4,{0,0,1,1},{1,0,1,1});
            cugeo_geometry_cuda_geometry_release(wide_regions);
            DeviceColumn point_source({point(true,1,1),point(false,10,10),point(false,NAN,NAN),{}},{true,true,true,false},2,stream,7,11);
            auto* wide_points=decode(context,point_source,CUGEO_GEOMETRY_CUDA_POINT,stream,3,true,true);
            expect_info(context,wide_points,CUGEO_GEOMETRY_CUDA_POINT,4,0,0,4,CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
            expect_pairing(context,wide_points,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,4,{1,0,0,0},{1,1,1,0});
            cugeo_geometry_cuda_geometry_release(wide_points);
        }
        // CUGEO_GEOMETRY_CUDA_ANY: one structural scan discovers the family and chooses the
        // layout (identity versions below 20 carry SRID 4326, the rest SRID 0). Each result must equal the kinded decode of the same column
        // (extents, exact family mask, predicate results) and the handle must
        // carry the chosen kind (evaluate_pairing checks it).
        {
            DeviceColumn source({point(true,1,1),point(false,10,10),point(false,NAN,NAN),{}},{true,true,true,false},2,stream,7,11);
            auto* any_points=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,5);
            expect_info(context,any_points,CUGEO_GEOMETRY_CUDA_POINT,4,0,0,4,CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
            expect_pairing(context,any_points,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,4,{1,0,0,0},{1,1,1,0});
            cugeo_geometry_cuda_geometry_release(any_points);
            auto* wide_any_points=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,6,true,true);
            expect_info(context,wide_any_points,CUGEO_GEOMETRY_CUDA_POINT,4,0,0,4,CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
            expect_pairing(context,wide_any_points,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,4,{1,0,0,0},{1,1,1,0});
            cugeo_geometry_cuda_geometry_release(wide_any_points);
        }
        {
            DeviceColumn source({dimensional_point(true,1001,1,1,101),dimensional_point(false,3001,10,10,302,402),
                                 ewkb_point(true,0x20000001u,1,1)},{true,true,true},0,stream);
            auto* any_dimensional=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,7,false);
            expect_info(context,any_dimensional,CUGEO_GEOMETRY_CUDA_POINT,3,0,0,3,CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
                        CUGEO_GEOMETRY_CUDA_AXES_MASK_XY|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM);
            expect_pairing(context,any_dimensional,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,3,{1,0,1},{1,1,1});
            cugeo_geometry_cuda_geometry_release(any_dimensional);
        }
        {
            DeviceColumn source({polygon(true,{}),{},polygon(false,square),mixed},{true,false,true,true},1,stream);
            auto* any_regions=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,53);
            expect_info(context,any_regions,CUGEO_GEOMETRY_CUDA_REGION,4,3,3,15,CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON);
            expect_pairing(context,one_point,any_regions,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,4,{0,0,1,1},{1,0,1,1});
            cugeo_geometry_cuda_geometry_release(any_regions);
            auto* wide_any_regions=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,54,true,true);
            expect_info(context,wide_any_regions,CUGEO_GEOMETRY_CUDA_REGION,4,3,3,15,CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON);
            expect_pairing(context,one_point,wide_any_regions,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,4,{0,0,1,1},{1,0,1,1});
            cugeo_geometry_cuda_geometry_release(wide_any_regions);
        }
        {
            // One Polygon constant (the resident zero-or-one relation shape).
            DeviceColumn source({polygon(false,square)},{true},0,stream);
            auto* any_constant=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,11,false);
            expect_info(context,any_constant,CUGEO_GEOMETRY_CUDA_REGION,1,1,1,5,CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON);
            expect_pairing(context,points,any_constant,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,4,{1,0,0,0},{1,1,1,0});
            cugeo_geometry_cuda_geometry_release(any_constant);
        }
        {
            DeviceColumn source({linestring(true,2,{0,0,2,2}),{},linestring(false,1002,{0,0,2,2},INFINITY)},
                                {true,false,true},0,stream);
            auto* any_lines=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,56);
            expect_info(context,any_lines,CUGEO_GEOMETRY_CUDA_REGION,3,2,2,4,CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING,CUGEO_GEOMETRY_CUDA_AXES_MASK_XY|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ);
            cugeo_geometry_cuda_geometry_release(any_lines);
        }
        {
            // No present row: the Point layout with the Point default mask.
            DeviceColumn nulls({{},{}},{false,false},0,stream);
            auto* any_nulls=decode(context,nulls,CUGEO_GEOMETRY_CUDA_ANY,stream,12);
            expect_info(context,any_nulls,CUGEO_GEOMETRY_CUDA_POINT,2,0,0,2,CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
            expect_pairing(context,any_nulls,one_region,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION,2,{0,0},{0,0});
            cugeo_geometry_cuda_geometry_release(any_nulls);
            DeviceColumn none({},{},0,stream);
            auto* any_empty=decode(context,none,CUGEO_GEOMETRY_CUDA_ANY,stream,58);
            expect_info(context,any_empty,CUGEO_GEOMETRY_CUDA_POINT,0,0,0,0,CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
            cugeo_geometry_cuda_geometry_release(any_empty);
        }
        {
            // A column mixing Points with regions takes the region layout:
            // a nonempty Point (Z projected to XY, as the operations require)
            // is family 1 with one part holding one vertex; NULL and EMPTY
            // Points hold no part.
            const std::vector<double> far={5,5,6,5,6,6,5,6,5,5};
            DeviceColumn source({point(true,1,1),polygon(true,square),{},point(false,NAN,NAN),point(false,10,10),
                                 dimensional_point(true,1001,1,1,5),polygon(false,far),point(true,2,1)},
                                {true,true,false,true,true,true,true,true},3,stream);
            for (const bool wide : {false,true}) {
                auto* mixed=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,wide ? 60 : 59,true,wide,INT32_MIN,
                                   CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY);
                expect_info(context,mixed,CUGEO_GEOMETRY_CUDA_REGION,8,6,6,14,CUGEO_GEOMETRY_CUDA_FAMILY_POINT|CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON);
                // Point rows intersect, contain and cover exactly the equal
                // Point; region rows keep their own semantics.
                expect_pairing(context,one_point,mixed,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,8,{1,1,0,0,0,1,0,0},
                               {1,1,0,1,1,1,1,1});
                expect_pairing(context,one_point,mixed,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,8,{1,1,0,0,0,1,0,0},
                               {1,1,0,1,1,1,1,1},CUGEO_GEOMETRY_CUDA_WITHIN);
                // A Point contains and covers an equal Point row (never a
                // Polygon row): Point-first Contains/Covers is equality there.
                for (const uint32_t operation : {uint32_t(CUGEO_GEOMETRY_CUDA_CONTAINS),uint32_t(CUGEO_GEOMETRY_CUDA_COVERS)})
                    expect_pairing(context,one_point,mixed,CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT,8,{1,0,0,0,0,1,0,0},
                                   {1,1,0,1,1,1,1,1},operation);
                // ST_Intersects against a literal Polygon: interior and
                // boundary Points (row 7 lies on the shell) both intersect.
                DeviceColumn literal_source({polygon(true,square)},{true},0,stream);
                auto* literal=decode(context,literal_source,CUGEO_GEOMETRY_CUDA_REGION,stream,61,false);
                cugeo_geometry_cuda_literal_region_intersects_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_literal_region_intersects_request);
                request.literal_row=0;request.first_row=0;request.row_count=8;
                cugeo_geometry_cuda_result* result=nullptr;cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
                check(cugeo_geometry_cuda_filter_literal_region_intersects(context,literal,mixed,&request,&result,nullptr,&diagnostic),diagnostic);
                std::vector<uint8_t> values(8),validity(8);
                check(cugeo_geometry_cuda_result_copy_booleans_host(result,values.data(),validity.data(),8,&diagnostic),diagnostic);
                cugeo_geometry_cuda_result_release(result);cugeo_geometry_cuda_geometry_release(literal);
                expect(values==std::vector<uint8_t>({1,1,0,0,0,1,0,1}),"mixed rows against a literal Polygon");
                cugeo_geometry_cuda_geometry_release(mixed);
            }
            // LineString beside Points; all-valid input.
            DeviceColumn lines({point(true,3,4),linestring(true,2,{0,0,2,2}),point(true,NAN,NAN)},{true,true,true},0,stream);
            auto* with_lines=decode(context,lines,CUGEO_GEOMETRY_CUDA_ANY,stream,62,false);
            expect_info(context,with_lines,CUGEO_GEOMETRY_CUDA_REGION,3,2,2,3,CUGEO_GEOMETRY_CUDA_FAMILY_POINT|CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING);
            cugeo_geometry_cuda_geometry_release(with_lines);
            // A region-layout row holds finite XY; a Point among region rows
            // with a NaN or infinite X or Y fails.
            for (const auto& bad : {point(true,NAN,1),point(false,1,-INFINITY)}) {
                DeviceColumn column({polygon(true,square),bad},{true,true},0,stream);
                cugeo_geometry_cuda_cuda_wkb_column_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
                input.kind=CUGEO_GEOMETRY_CUDA_ANY;input.rows=2;input.payload=column.payload;input.payload_bytes=column.payload_bytes;
                input.offsets=column.offsets;input.offsets_bytes=12;input.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
                input.identity=identity(63);input.producer_stream=stream;
                cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,nullptr);
                cugeo_geometry_cuda_geometry* out=nullptr;const auto before=owned_bytes(context);
                cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
                const auto status=cugeo_geometry_cuda_geometry_decode_wkb_device(context,&input,&out,nullptr,&diagnostic);
                expect(status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!out&&std::strstr(diagnostic.message,"invalid WKB row 1: non-finite coordinate"),
                       "mixed Point coordinate diagnostic");
                expect(owned_bytes(context)==before,"rejected mixed decode retained provider allocation");
            }
        }
        // CUGEO_GEOMETRY_CUDA_ANY reports the same malformed-record diagnostics.
        // CUGEO_GEOMETRY_CUDA_ANY admits a GeometryCollection row into CUGEO_GEOMETRY_CUDA_WKB storage, a
        // mixed column with one; the structural, closure, finite-coordinate
        // and embedded-SRID rules reach its members at any depth, and
        // CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY, which would drop its Z, is refused.
        {
            DeviceColumn mixed({polygon(true,square),{},point(true,1,1),
                                collection(false,7,{point(true,2,2),collection(true,7,{polygon(false,square)}),
                                                    linestring(true,2,{})})},{true,false,true,true},0,stream);
            const auto out=decode_outputs(context,mixed,CUGEO_GEOMETRY_CUDA_ANY,stream,101);
            expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.kind==CUGEO_GEOMETRY_CUDA_WKB && out.info.rows==4 &&
                   out.info.family_mask==(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_POINT|CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION) &&
                   out.report.failed_rows==0 &&
                   out.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL,
                       CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN}),
                   "GeometryCollection admission: "+out.message);
            DeviceColumn z({collection(true,1007,{dimensional_point(true,1001,1,1,5)})},{true},0,stream);
            const auto projected=decode_outputs(context,z,CUGEO_GEOMETRY_CUDA_ANY,stream,102,CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY);
            expect(projected.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && projected.message.find("PROJECT_XY")!=std::string::npos,
                   "GeometryCollection Z projection: "+projected.message);
        }
        invalid_case(context,stream,collection(true,7,{collection(true,7,{polygon(true,{0,0,2,0,2,2,0,2,1,1})})}),"ring",CUGEO_GEOMETRY_CUDA_ANY);
        invalid_case(context,stream,collection(true,7,{point(true,NAN,1)}),"coordinate",CUGEO_GEOMETRY_CUDA_ANY);
        invalid_case(context,stream,collection(true,7,{ewkb_point(true,0x20000001u,1,1)}),"embedded EWKB SRID",CUGEO_GEOMETRY_CUDA_ANY,CUGEO_GEOMETRY_CUDA_UNSUPPORTED);
        {
            auto missing=collection(true,7,{point(true,1,1)});missing[5]=2;
            invalid_case(context,stream,missing,"truncated",CUGEO_GEOMETRY_CUDA_ANY);
        }
        invalid_case(context,stream,truncated,"truncated",CUGEO_GEOMETRY_CUDA_ANY);
        invalid_case(context,stream,truncated_dimensional,"truncated",CUGEO_GEOMETRY_CUDA_ANY);
        invalid_case(context,stream,polygon(true,{0,0,2,0,2,2,0,2,1,1}),"ring",CUGEO_GEOMETRY_CUDA_ANY);
        descriptor_case(context,stream,"prefix-scan domain",CUGEO_GEOMETRY_CUDA_CAPACITY,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.kind=CUGEO_GEOMETRY_CUDA_ANY;in.rows=uint64_t(INT32_MAX)*32;});
        descriptor_case(context,stream,"unsupported WKB geometry kind",CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.kind=4;});
        descriptor_case(context,stream,"unknown WKB column flags",CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.flags=1u<<31;});
        descriptor_case(context,stream,"offsets span/extent mismatch",CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn& c){in.flags=CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;
                in.offsets=reinterpret_cast<const int32_t*>(c.offsets64);});
        descriptor_case(context,stream,"misaligned WKB offsets",CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn& c){in.flags=CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;in.offsets_bytes=16;
                in.offsets=reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(c.offsets64)+4);});
        descriptor_case(context,stream,"2^56-row domain",CUGEO_GEOMETRY_CUDA_CAPACITY,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.rows=uint64_t(1)<<56;});
        // rows+1 above the struct-scan limit (INT_MAX tiles of >= 32 items) is
        // CAPACITY before any span check, not a device error from CUB sizing.
        descriptor_case(context,stream,"prefix-scan domain",CUGEO_GEOMETRY_CUDA_CAPACITY,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.rows=uint64_t(INT32_MAX)*32;});
        descriptor_case(context,stream,"2^60-byte offset domain",CUGEO_GEOMETRY_CUDA_CAPACITY,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.payload_bytes=uint64_t(1)<<60;});
        // MultiPoint and MultiLineString decode into the region layout: one
        // part per member, a nonempty member's holding one coordinate
        // sequence and an EMPTY member's (all-NaN Point, pointless
        // LineString) none.
        {
            DeviceColumn source({collection(true,4,{point(true,1,1),point(false,2,2)}),
                                 collection(false,4,{point(false,NAN,NAN),point(true,3,3)}),
                                 collection(true,5,{linestring(true,2,{0,0,1,1}),linestring(false,2,{}),
                                                    linestring(false,2,{2,2,3,3,4,4})}),
                                 collection(true,4,{}),{}},{true,true,true,true,false},0,stream);
            auto* multis=decode(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,70);
            // The NULL row adds no family under an explicit kind either.
            expect_info(context,multis,CUGEO_GEOMETRY_CUDA_REGION,5,7,5,8,CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING);
            auto* any_multis=decode(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,71);
            expect_info(context,any_multis,CUGEO_GEOMETRY_CUDA_REGION,5,7,5,8,CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING);
            // No operation executes them yet: every region operand fails closed.
            cugeo_geometry_cuda_pairing_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
            request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT;request.pair_count=5;
            cugeo_geometry_cuda_result* result=nullptr;cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            expect(cugeo_geometry_cuda_evaluate_pairing(context,one_point,any_multis,&request,&result,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   !result && std::strstr(diagnostic.message,"not executable"),"MultiPoint/MultiLineString escaped the pairing gate");
            const cugeo_geometry_cuda_group_keys group=row_ordinal_index::keys(5);
            cugeo_geometry_cuda_index* index=nullptr;diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            expect(cugeo_geometry_cuda_index_prepare(context,multis,&group,&index,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !index &&
                   std::strstr(diagnostic.message,"not executable"),"MultiPoint/MultiLineString escaped the index gate");
            cugeo_geometry_cuda_geometry_release(multis);cugeo_geometry_cuda_geometry_release(any_multis);
            // Z/M members, EWKB root SRID, independent member byte orders.
            DeviceColumn dimensional({collection(false,0xa0000004u,{ewkb_point(true,0x80000001u,1,1),ewkb_point(false,0x80000001u,2,2)},true),
                                      collection(true,3005,{linestring(false,3002,{0,0,1,1}),linestring(true,3002,{2,2,3,3})})},
                                     {true,true},0,stream);
            auto* dimensional_multis=decode(context,dimensional,CUGEO_GEOMETRY_CUDA_REGION,stream,72,true,false,4326);
            expect_info(context,dimensional_multis,CUGEO_GEOMETRY_CUDA_REGION,2,4,4,6,CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,
                        CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM);
            cugeo_geometry_cuda_geometry_release(dimensional_multis);
        }
        // Per-row status, per-row SRID and the report: every row is validated
        // and the decode fails closed on the lowest failing row.
        {
            auto open_ring=polygon(true,{0,0,2,0,2,2,0,2,1,1});auto truncated_polygon=polygon(true,square);truncated_polygon.pop_back();
            auto bad_order=polygon(true,square);bad_order[0]=7;auto trailing_polygon=polygon(false,square);trailing_polygon.push_back(1);
            const std::vector<std::vector<uint8_t>> records{
                polygon(true,square),{},truncated_polygon,ewkb(polygon(false,square),4326),collection(true,7,{}),open_ring,
                linestring(true,2,{0,0,INFINITY,1}),collection(true,4,{point(true,1,1),point(false,2,2)}),point(true,1,1),
                bad_order,trailing_polygon,collection(true,1006,{polygon_as(true,3,square)}),
                ewkb(collection(true,5,{linestring(true,2,{0,0,1,1})}),3857)};
            DeviceColumn source(records,{true,false,true,true,true,true,true,true,true,true,true,true,true},3,stream);
            // Declared 4326: rows without an EWKB SRID inherit it, the 3857 row mismatches.
            const auto out=decode_outputs(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,80,0,4326);
            const std::vector<uint8_t> statuses{CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL,CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,
                CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION,CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED,
                CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE,CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED,
                CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER,CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES,CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH,
                CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH};
            expect(out.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && out.message=="invalid WKB row 2: truncated record (9 failing rows)",
                   "per-row failure diagnostic: "+out.message);
            expect(out.row_status==statuses,"per-row statuses");
            expect(out.row_srid==std::vector<int32_t>({4326,0,0,4326,0,4326,4326,4326,0,0,0,0,3857}),"per-row SRIDs");
            const auto& r=out.report;
            expect(r.row_statuses_final==1 && r.failed_rows==9 && r.first_failure_row==2 &&
                   r.first_failure_status==CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED && r.first_failure_family==0 &&
                   r.family_mask==(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT) &&
                   r.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && r.srid_min==4326 && r.srid_max==4326 &&
                   r.first_region_row==0 && r.first_point_row==UINT64_MAX,"per-row failure report");
        }
        {
            // SRID policy: an EWKB SRID that differs from identity.srid fails
            // closed with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH on the lowest such row; rows
            // without one inherit identity.srid.
            DeviceColumn mixed({ewkb(polygon(true,square),4326),ewkb(polygon(false,square),3857),polygon(true,square),
                                ewkb(polygon(true,square),3857)},{true,true,true,true},0,stream);
            const auto crs=decode_outputs(context,mixed,CUGEO_GEOMETRY_CUDA_REGION,stream,87,0,4326);
            expect(crs.status==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
                   crs.message=="invalid WKB row 1: EWKB SRID differs from the column SRID (2 failing rows)",
                   "SRID mismatch diagnostic: "+crs.message);
            expect(crs.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH,
                                                         CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH}) &&
                   crs.row_srid==std::vector<int32_t>({4326,3857,4326,3857}) && crs.report.first_failure_row==1 &&
                   crs.report.first_failure_status==CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH,"SRID mismatch statuses");
            const auto undeclared=decode_outputs(context,mixed,CUGEO_GEOMETRY_CUDA_REGION,stream,88,0,0);
            expect(undeclared.status==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && undeclared.report.failed_rows==3 &&
                   undeclared.row_srid==std::vector<int32_t>({4326,3857,0,3857}),"SRID 0 column with EWKB SRIDs");
            DeviceColumn plain({polygon(true,square),{},polygon(false,square)},{true,false,true},0,stream);
            const auto inherited=decode_outputs(context,plain,CUGEO_GEOMETRY_CUDA_REGION,stream,89,0,3857);
            expect(inherited.status==CUGEO_GEOMETRY_CUDA_SUCCESS && inherited.row_srid==std::vector<int32_t>({3857,0,3857}) &&
                   inherited.report.srid_min==3857 && inherited.report.srid_max==3857,"inherited SRID");
        }
        {
            // Encodings: the SRID flag may mark an ISO code; Z/M flags over an
            // ISO Z/M code restate the dimension. ISO members of EWKB multis
            // (and the reverse) are accepted when the dimension agrees.
            DeviceColumn iso_srid({ewkb_point(true,0x20000000u|1001u,1,2),ewkb_point(false,0x20000000u|3001u,3,4)},
                                  {true,true},0,stream);
            const auto accepted=decode_outputs(context,iso_srid,CUGEO_GEOMETRY_CUDA_POINT,stream,90,0,4326);
            expect(accepted.status==CUGEO_GEOMETRY_CUDA_SUCCESS && accepted.info.axes_mask==(CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM) &&
                   accepted.row_srid==std::vector<int32_t>({4326,4326}),"SRID flag over ISO code: "+accepted.message);
            DeviceColumn restated({ewkb_point(false,0x80000000u|1001u,1,2)},{true},0,stream);
            const auto rejected=decode_outputs(context,restated,CUGEO_GEOMETRY_CUDA_POINT,stream,93);
            expect(rejected.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && rejected.row_status[0]==CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION &&
                   rejected.message=="invalid WKB row 0: unsupported dimensional or EWKB type","Z flag over ISO Z code");
            DeviceColumn members({collection(true,0x80000004u,{dimensional_point(false,1001,1,1,5),ewkb_point(true,0x80000001u,2,2)}),
                                  collection(false,1004,{ewkb_point(true,0x80000001u,3,3),dimensional_point(true,1001,4,4,6)}),
                                  collection(true,1004,{ewkb_point(true,0x40000001u,3,3)})},{true,true,true},0,stream);
            const auto mixed=decode_outputs(context,members,CUGEO_GEOMETRY_CUDA_REGION,stream,94);
            expect(mixed.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   mixed.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN,
                                                           CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH}) &&
                   mixed.report.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ,"mixed ISO/EWKB member encodings: "+mixed.message);
            // Big-endian EWKB rejections still name their family.
            DeviceColumn big({ewkb(polygon(false,square),4326),collection(false,0xa0000007u,{},true)},{true,true},0,stream);
            const auto family=decode_outputs(context,big,CUGEO_GEOMETRY_CUDA_POINT,stream,95,0,4326);
            expect(family.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && family.report.first_failure_family==3 &&
                   family.message=="invalid WKB row 0: unsupported geometry family Polygon (2 failing rows)" &&
                   family.row_status[1]==CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION,"big-endian EWKB family: "+family.message);
            DeviceColumn big_gc({collection(false,0xa0000007u,{},true)},{true},0,stream);
            const auto gc=decode_outputs(context,big_gc,CUGEO_GEOMETRY_CUDA_REGION,stream,96,0,4326);
            expect(gc.report.first_failure_family==7 &&
                   gc.message=="invalid WKB row 0: unsupported geometry family GeometryCollection","big-endian EWKB Z GeometryCollection");
            // A count above INT32_MAX is COUNT_OVERFLOW (code 12).
            std::vector<uint8_t> huge{1};u32(huge,2,true);u32(huge,0x80000000u,true);
            DeviceColumn overflow({huge},{true},0,stream);
            const auto count=decode_outputs(context,overflow,CUGEO_GEOMETRY_CUDA_REGION,stream,97);
            expect(count.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && count.row_status[0]==CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW &&
                   count.message=="invalid WKB row 0: count overflow","count overflow");
            // MultiPoint members: a partially NaN or an infinite member is non-finite.
            DeviceColumn members_nonfinite({collection(true,4,{point(true,NAN,1),point(true,1,1)}),
                                            collection(false,4,{point(true,1,1),point(false,-INFINITY,1)}),
                                            collection(true,4,{point(true,NAN,NAN),point(true,1,1)})},{true,true,true},0,stream);
            const auto nonfinite=decode_outputs(context,members_nonfinite,CUGEO_GEOMETRY_CUDA_REGION,stream,98);
            expect(nonfinite.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   nonfinite.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE,
                       CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE,CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN}),"MultiPoint non-finite members");
            // CUGEO_GEOMETRY_CUDA_ANY mixing Point and regions decodes and reports both first rows.
            DeviceColumn any_mix({{},polygon(true,square),point(true,1,1),point(false,2,2)},{false,true,true,true},0,stream);
            const auto mix=decode_outputs(context,any_mix,CUGEO_GEOMETRY_CUDA_ANY,stream,99);
            expect(mix.status==CUGEO_GEOMETRY_CUDA_SUCCESS && mix.report.row_statuses_final==1 && mix.report.failed_rows==0 &&
                   mix.report.first_point_row==2 &&
                   mix.report.first_region_row==1 && mix.report.family_mask==(CUGEO_GEOMETRY_CUDA_FAMILY_POINT|CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
                   "CUGEO_GEOMETRY_CUDA_ANY mixed first rows");
            // A reused report is cleared even when the descriptor is rejected.
            const auto early=decode_outputs(context,overflow,CUGEO_GEOMETRY_CUDA_REGION,stream,100,1u<<31);
            expect(early.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && early.report.failed_rows==0 && early.report.first_point_row==0 &&
                   early.report.struct_size==sizeof(cugeo_geometry_cuda_cuda_wkb_decode_report),"stale report after an early rejection");
        }
        {
            // The lowest failing row decides the status class and names its family.
            DeviceColumn source({polygon(true,square),collection(false,0x20000007u,{},true),polygon(true,{0,0,1,1,0,0})},
                                {true,true,true},0,stream);
            const auto out=decode_outputs(context,source,CUGEO_GEOMETRY_CUDA_REGION,stream,81);
            expect(out.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   out.message=="invalid WKB row 1: unsupported geometry family GeometryCollection (2 failing rows)",
                   "capability-gap diagnostic: "+out.message);
            expect(out.report.first_failure_family==7 && out.report.failed_rows==2 &&
                   out.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION,
                                                         CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS}),"capability-gap statuses");
            DeviceColumn points({point(true,1,1),polygon(false,square)},{true,true},0,stream);
            const auto rejected=decode_outputs(context,points,CUGEO_GEOMETRY_CUDA_POINT,stream,82);
            expect(rejected.status==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && rejected.report.first_failure_family==3 &&
                   rejected.message=="invalid WKB row 1: unsupported geometry family Polygon","family-not-requested report");
        }
        {
            // Success: uniform EWKB SRID, Z/M retained, statuses and SRIDs final.
            DeviceColumn source({ewkb_point(true,0xa0000001u,1,1),{},ewkb_point(false,0xe0000001u,10,10),
                                 ewkb_point(true,0x20000001u,NAN,NAN)},{true,false,true,true},0,stream);
            const auto out=decode_outputs(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,83,0,4326);
            expect(out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && out.info.kind==CUGEO_GEOMETRY_CUDA_POINT &&
                   out.info.axes_mask==(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM),"EWKB point decode: "+out.message);
            expect(out.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL,CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN,
                                                         CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN}) &&
                   out.row_srid==std::vector<int32_t>({4326,0,4326,4326}),"EWKB point statuses and SRIDs");
            expect(out.report.row_statuses_final==1 && out.report.failed_rows==0 && out.report.first_failure_row==0 &&
                   out.report.srid_min==4326 && out.report.srid_max==4326 && out.report.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
                   "EWKB point report");
            // The planar projection validates identically, reports the
            // observed dimensions and lays the geometry out as XY.
            const auto planar=decode_outputs(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,86,CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY,4326);
            expect(planar.status==CUGEO_GEOMETRY_CUDA_SUCCESS && planar.info.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY &&
                   planar.report.axes_mask==(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM) &&
                   planar.row_status==out.row_status && planar.row_srid==out.row_srid,"EWKB planar projection: "+planar.message);
            DeviceColumn nulls({{}},{false},0,stream);
            const auto none=decode_outputs(context,nulls,CUGEO_GEOMETRY_CUDA_REGION,stream,84);
            expect(none.status==CUGEO_GEOMETRY_CUDA_SUCCESS && none.report.srid_min==INT32_MAX && none.report.srid_max==INT32_MIN &&
                   none.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL}),"all-NULL report");
            for(auto family:{CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING,CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT,
                             CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON}) {
                const auto typed=decode_outputs(context,nulls,CUGEO_GEOMETRY_CUDA_ANY,stream,101,0,0,family);
                expect(typed.status==CUGEO_GEOMETRY_CUDA_SUCCESS && typed.info.kind==CUGEO_GEOMETRY_CUDA_REGION &&
                       typed.info.family_mask==family && typed.report.family_mask==0 &&
                       typed.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL}),
                       "declared all-NULL family and observed absence");
            }
            const auto wrong_kind=decode_outputs(context,nulls,CUGEO_GEOMETRY_CUDA_POINT,stream,102,0,0,CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING);
            expect(wrong_kind.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"declared family incompatible with kind");
            const auto wrong_family=decode_outputs(context,source,CUGEO_GEOMETRY_CUDA_ANY,stream,103,0,4326,CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON);
            expect(wrong_family.status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"present row outside declared families");
            // A column mixing Point and Polygon decodes (region layout) with
            // final statuses.
            DeviceColumn mixed_column({point(true,1,1),polygon(true,square)},{true,true},0,stream);
            const auto mixed_out=decode_outputs(context,mixed_column,CUGEO_GEOMETRY_CUDA_ANY,stream,85);
            expect(mixed_out.status==CUGEO_GEOMETRY_CUDA_SUCCESS && mixed_out.info.kind==CUGEO_GEOMETRY_CUDA_REGION &&
                   mixed_out.report.row_statuses_final==1 && mixed_out.report.failed_rows==0 &&
                   mixed_out.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN}),
                   "mixed column report");
        }
        {
            // Host ingress is the device decoder over staged copies: every
            // status, message, per-row output, report fact and layout agrees.
            const auto far=polygon(false,{10,10,12,10,12,12,10,12,10,10});
            DeviceColumn ewkb_points({ewkb_point(true,0xa0000001u,1,1),{},ewkb_point(false,0xe0000001u,10,10),
                                      ewkb_point(true,0x20000001u,NAN,NAN)},{true,false,true,true},3,stream,5,7);
            DeviceColumn srid_mix({ewkb(point(true,1,1),4326),ewkb(point(true,2,2),3857),point(true,3,3)},
                                  {true,true,true},0,stream);
            DeviceColumn srid_zero({point(true,1,1),{},point(false,2,2)},{true,false,true},0,stream);
            DeviceColumn regions_column({polygon(true,square),{},multipolygon(true,{far,polygon(true,square)}),
                                         collection(true,5,{linestring(true,2,{0,0,1,1})})},{true,false,true,true},0,stream);
            DeviceColumn bad({polygon(true,{0,0,1,1,0,0}),collection(false,0x20000007u,{},true)},{true,true},0,stream);
            DeviceColumn empty({},{},0,stream);
            struct Case { const DeviceColumn* column; uint32_t kind,flags; int32_t srid; cugeo_geometry_cuda_status status; };
            const Case cases[]={{&ewkb_points,CUGEO_GEOMETRY_CUDA_ANY,0,4326,CUGEO_GEOMETRY_CUDA_SUCCESS},
                                {&ewkb_points,CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY,4326,CUGEO_GEOMETRY_CUDA_SUCCESS},
                                {&srid_mix,CUGEO_GEOMETRY_CUDA_POINT,0,4326,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH},
                                {&srid_mix,CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID,4326,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH},
                                {&srid_zero,CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID,0,CUGEO_GEOMETRY_CUDA_SUCCESS},
                                {&regions_column,CUGEO_GEOMETRY_CUDA_REGION,0,0,CUGEO_GEOMETRY_CUDA_SUCCESS},
                                {&bad,CUGEO_GEOMETRY_CUDA_REGION,0,4326,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR},
                                {&empty,CUGEO_GEOMETRY_CUDA_ANY,0,4326,CUGEO_GEOMETRY_CUDA_SUCCESS}};
            uint64_t version=200;
            for(const auto& c:cases){
                const auto device=decode_outputs(context,*c.column,c.kind,stream,version++,c.flags,c.srid);
                const auto host=decode_host_outputs(context,*c.column,c.kind,version++,c.flags,c.srid);
                expect(device.status==c.status && host.status==c.status && host.message==device.message,
                       "host/device WKB status: "+host.message+" vs "+device.message);
                expect(host.row_status==device.row_status && host.row_srid==device.row_srid,"host/device WKB row outputs");
                expect(std::memcmp(&host.report,&device.report,sizeof(host.report))==0,"host/device WKB report");
                expect(host.info.kind==device.info.kind && host.info.rows==device.info.rows &&
                       host.info.parts==device.info.parts && host.info.rings==device.info.rings &&
                       host.info.vertices==device.info.vertices && host.info.family_mask==device.info.family_mask &&
                       host.info.axes_mask==device.info.axes_mask,"host/device WKB layout");
            }
            // ST_AsEWKB omits the SRID exactly when it is 0, so under
            // CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID a record without one is SRID 0 and never
            // inherits the column's.
            const auto postgis=decode_outputs(context,srid_mix,CUGEO_GEOMETRY_CUDA_POINT,stream,version++,CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID,4326);
            expect(postgis.row_status==std::vector<uint8_t>({CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH,
                                                             CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH}) &&
                   postgis.row_srid==std::vector<int32_t>({4326,3857,0}) && postgis.report.failed_rows==2 &&
                   postgis.message=="invalid WKB row 1: EWKB SRID differs from the column SRID (2 failing rows)",
                   "PostGIS SRID 0 is not inherited: "+postgis.message);
            const auto inherited=decode_outputs(context,srid_mix,CUGEO_GEOMETRY_CUDA_POINT,stream,version++,0,4326);
            expect(inherited.row_srid==std::vector<int32_t>({4326,3857,4326}) && inherited.report.failed_rows==1,
                   "plain records inherit the column SRID without CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID");
            const auto zero=decode_outputs(context,srid_zero,CUGEO_GEOMETRY_CUDA_POINT,stream,version++,CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID,0);
            expect(zero.status==CUGEO_GEOMETRY_CUDA_SUCCESS && zero.report.srid_min==0 && zero.report.srid_max==0 &&
                   zero.row_srid==std::vector<int32_t>({0,0,0}),"PostGIS SRID 0 column");
            // Host descriptor checks the device decoder cannot make on staging.
            cugeo_geometry_cuda_wkb_host_column_desc in=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_wkb_host_column_desc);
            in.kind=CUGEO_GEOMETRY_CUDA_POINT;in.rows=1;in.payload_bytes=ewkb_points.payload_bytes;in.payload=nullptr;
            in.offsets=ewkb_points.host_offsets.data();in.offsets_bytes=8;in.identity=identity(300);
            cugeo_geometry_cuda_diagnostic hd=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);cugeo_geometry_cuda_geometry* none=nullptr;
            expect(cugeo_geometry_cuda_geometry_decode_wkb_host(context,&in,&none,nullptr,&hd)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !none &&
                   std::string(hd.message)=="missing WKB payload","host WKB missing payload");
            in.payload=ewkb_points.host_payload.data();
            in.offsets=reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(ewkb_points.host_offsets.data())+2);
            expect(cugeo_geometry_cuda_geometry_decode_wkb_host(context,&in,&none,nullptr,&hd)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !none &&
                   std::string(hd.message)=="missing or misaligned WKB offsets","host WKB misaligned offsets");
            in.offsets=ewkb_points.host_offsets.data();in.offsets_bytes=12;
            expect(cugeo_geometry_cuda_geometry_decode_wkb_host(context,&in,&none,nullptr,&hd)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !none &&
                   std::string(hd.message)=="WKB offsets span/extent mismatch","host WKB offsets extent");
            // reserved[] is checked by the shared descriptor admission.
            in.offsets_bytes=8;in.reserved[3]=1;
            const auto reserved_status=cugeo_geometry_cuda_geometry_decode_wkb_host(context,&in,&none,nullptr,&hd);
            expect(reserved_status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !none &&
                   std::string(hd.message)=="nonzero reserved field",
                   "host WKB reserved words: "+std::to_string(reserved_status)+" "+hd.message);
        }
        descriptor_case(context,stream,"nonzero reserved field",CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.reserved[0]=1;});
        descriptor_case(context,stream,"row status span/extent mismatch",CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn&){in.row_status_bytes=1;});
        descriptor_case(context,stream,"row SRID span/extent mismatch",CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn& c){in.row_srid=reinterpret_cast<int32_t*>(c.offsets64);in.row_srid_bytes=8;});
        descriptor_case(context,stream,"row SRID span/extent mismatch",CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            [](cugeo_geometry_cuda_cuda_wkb_column_desc& in,const DeviceColumn& c){
                in.row_srid=reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(c.offsets64)+2);in.row_srid_bytes=4;});
        explicit_srid(context,stream);
        record_srid(context,stream);
        nonfinite_points(context,stream);
        empty_members(context,stream);
        overlapping_outputs(context,stream);
        empty_spans(context,stream);
        admit_rejected(context,stream);
        cugeo_geometry_cuda_geometry_release(points);cugeo_geometry_cuda_geometry_release(dimensional_points);cugeo_geometry_cuda_geometry_release(one_region);cugeo_geometry_cuda_geometry_release(one_point);cugeo_geometry_cuda_geometry_release(regions);cugeo_geometry_cuda_geometry_release(mixed_regions);
        cuda(cudaStreamDestroy(stream));cugeo_geometry_cuda_context_release(context);
        std::cout<<"host and device WKB Point/LineString/Polygon/MultiPoint/MultiLineString/MultiPolygon/ANY decode, null/empty, Z/M, EWKB SRID, per-row status, endian, int64-offset and lifetime contracts pass\n";
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}return 0;
}
