// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "../../src/geometry/region_layout.h"
#include "../../src/io/wkb_decode.h"
#include "empty_members_wkb_fixture.hpp"
#include "wkb_decode_oracle.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void expect(bool value,const std::string& message) { if (!value) throw std::runtime_error(message); }
void check_cuda(cudaError_t status,const char* what) {
    if (status!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}
void check_cuda(int status,const char* what) { check_cuda(static_cast<cudaError_t>(status),what); }

using Record=std::vector<uint8_t>;
using V=std::array<double,4>;
const double nan_=std::numeric_limits<double>::quiet_NaN(),inf_=std::numeric_limits<double>::infinity();
void u32(Record& out,uint32_t value,bool little) {
    for (unsigned i=0;i<4;++i) out.push_back(uint8_t(value>>(8*(little ? i : 3-i))));
}
void f64(Record& out,double value,bool little) {
    uint64_t bits=0;std::memcpy(&bits,&value,8);
    for (unsigned i=0;i<8;++i) out.push_back(uint8_t(bits>>(8*(little ? i : 7-i))));
}
// Encoding of one record header: ISO (family + 1000*dimension) or EWKB flags,
// with an optional SRID (EWKB, or iso_srid: the SRID flag over an ISO code).
struct Enc { bool little=true; uint32_t dim=CUGEO_GEOMETRY_CUDA_XY; bool ewkb=false; int64_t srid=-1; bool iso_srid=false; };
uint32_t type_word(uint32_t family,const Enc& e) {
    if (e.iso_srid && e.srid>=0) return (family+1000u*e.dim)|0x20000000u;
    if (e.ewkb || e.srid>=0)
        return family|((e.dim&1u) ? 0x80000000u : 0u)|((e.dim&2u) ? 0x40000000u : 0u)|(e.srid>=0 ? 0x20000000u : 0u);
    return family+1000u*e.dim;
}
Record head(uint32_t family,const Enc& e) {
    Record out{uint8_t(e.little)};u32(out,type_word(family,e),e.little);
    if (e.srid>=0) u32(out,uint32_t(e.srid),e.little);
    return out;
}
void vertex(Record& out,const V& v,const Enc& e) {
    f64(out,v[0],e.little);f64(out,v[1],e.little);
    if (e.dim&1u) f64(out,v[2],e.little);
    if (e.dim&2u) f64(out,v[3],e.little);
}
Record point(const Enc& e,const V& v) { Record out=head(1,e);vertex(out,v,e);return out; }
Record line(const Enc& e,const std::vector<V>& vs) {
    Record out=head(2,e);u32(out,uint32_t(vs.size()),e.little);for (auto& v:vs) vertex(out,v,e);return out;
}
Record polygon(const Enc& e,const std::vector<std::vector<V>>& rings) {
    Record out=head(3,e);u32(out,uint32_t(rings.size()),e.little);
    for (auto& ring:rings) { u32(out,uint32_t(ring.size()),e.little);for (auto& v:ring) vertex(out,v,e); }
    return out;
}
Record multi(uint32_t family,const Enc& e,const std::vector<Record>& members) {
    Record out=head(family,e);u32(out,uint32_t(members.size()),e.little);
    for (auto& m:members) out.insert(out.end(),m.begin(),m.end());return out;
}
// A member header repeats the parent's dimension without SRID.
Enc member(const Enc& parent,bool little) { Enc e=parent;e.little=little;e.srid=-1;return e; }
std::vector<V> xy(const std::vector<double>& values) {
    std::vector<V> out;for (size_t i=0;i+1<values.size();i+=2) out.push_back({values[i],values[i+1],0,0});return out;
}
std::vector<V> with_zm(std::vector<V> vs,double base) {
    for (size_t i=0;i<vs.size();++i) { vs[i][2]=base+double(i);vs[i][3]=-base-double(i); }return vs;
}
std::vector<V> ring(std::mt19937_64& random,uint32_t vertices,double cx,double cy,double radius) {
    std::vector<V> out;std::uniform_real_distribution<double> jitter(0.5,1.0),zm(-50,50);
    for (uint32_t i=0;i+1<vertices;++i) {
        const double angle=6.283185307179586*double(i)/double(vertices-1),r=radius*jitter(random);
        out.push_back({cx+r*std::cos(angle),cy+r*std::sin(angle),zm(random),zm(random)});
    }
    V last=out[0];last[2]=zm(random);last[3]=zm(random);out.push_back(last);return out;
}
Enc random_enc(std::mt19937_64& random) {
    Enc e;e.little=random()&1;e.dim=uint32_t(random()%4);e.ewkb=(random()%3)==0;
    // Random columns keep identity.srid 0, so an explicit SRID agrees with it
    // (mismatches are fixture cases; one per bulk column would reject it).
    if ((random()%4)==0) e.srid=0;
    return e;
}
Record random_polygon_body(std::mt19937_64& random,const Enc& e,unsigned max_holes,uint32_t max_vertices) {
    std::uniform_int_distribution<uint32_t> vertices(4,max_vertices);std::uniform_int_distribution<unsigned> holes(0,max_holes);
    std::uniform_real_distribution<double> center(-180,180);
    const double cx=center(random),cy=center(random)/2;std::vector<std::vector<V>> rings{ring(random,vertices(random),cx,cy,1)};
    for (unsigned h=holes(random);h;--h) rings.push_back(ring(random,vertices(random),cx,cy,0.2));
    return polygon(e,rings);
}
std::vector<V> random_line(std::mt19937_64& random,uint32_t max) {
    std::uniform_int_distribution<uint32_t> n(0,max);uint32_t count=n(random);if (count==1) count=2;
    std::uniform_real_distribution<double> value(-100,100);std::vector<V> out;
    for (uint32_t i=0;i<count;++i) out.push_back({value(random),value(random),value(random),value(random)});
    return out;
}
Record random_region(std::mt19937_64& random) {
    const Enc e=random_enc(random);std::bernoulli_distribution coin(0.5);
    switch (random()%12) {
    case 0: return polygon(e,{});
    case 1: return multi(6,e,{});
    case 2: return line(e,random_line(random,40));
    case 3: case 4: return random_polygon_body(random,e,2,64);
    case 5: case 6: {
        std::vector<Record> members;std::uniform_real_distribution<double> value(-90,90);
        for (unsigned p=random()%7;p;--p) {
            const Enc m=member(e,coin(random));
            members.push_back(random()%6==0 ? point(m,{nan_,nan_,nan_,nan_})
                                            : point(m,{value(random),value(random),value(random),value(random)}));
        }
        return multi(4,e,members);
    }
    case 7: case 8: {
        std::vector<Record> members;
        for (unsigned p=random()%6;p;--p) members.push_back(line(member(e,coin(random)),random()%5==0 ? std::vector<V>{} : random_line(random,20)));
        return multi(5,e,members);
    }
    default: {
        std::vector<Record> members;
        for (unsigned p=random()%7;p;--p) {
            const Enc m=member(e,coin(random));
            members.push_back(coin(random) ? random_polygon_body(random,m,2,32) : polygon(m,{}));
        }
        return multi(6,e,members);
    }
    }
}
Record random_point(std::mt19937_64& random) {
    const Enc e=random_enc(random);std::uniform_real_distribution<double> value(-180,180);
    switch (random()%10) {
    case 0: return point(e,{nan_,nan_,nan_,nan_});
    case 1: return point(e,{value(random),value(random),nan_,inf_});   // Z/M are copied, not validated
    default: return point(e,{value(random),value(random),value(random),value(random)});
    }
}

// Host column plus the physical placement used for both decoders.
struct Column {
    std::vector<Record> records;
    std::vector<bool> valid;
    uint64_t bit_offset=0;     // validity bit of logical row 0
    uint64_t base_padding=0;   // payload pointer misalignment (0..7)
    uint64_t prefix_bytes=0,suffix_bytes=0;
    uint64_t slice_begin=0,slice_end=UINT64_MAX; // logical view of the rows
    bool bitmap=true;
    std::vector<int64_t> offsets_override; // full-column offsets, when non-empty
    int32_t srid=0;            // identity.srid
    bool postgis_srid=false;   // CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID: an absent record SRID is 0
};
template<class T> struct DeviceArray {
    T* data=nullptr;uint64_t count=0;
    explicit DeviceArray(uint64_t n):count(n) { if (n) check_cuda(cudaMalloc(&data,n*sizeof(T)),"cudaMalloc"); }
    ~DeviceArray() { if (data) cudaFree(data); }
    DeviceArray(const DeviceArray&)=delete;DeviceArray& operator=(const DeviceArray&)=delete;
    std::vector<T> host(cudaStream_t stream) const {
        std::vector<T> out(count);
        if (count) check_cuda(cudaMemcpyAsync(out.data(),data,count*sizeof(T),cudaMemcpyDeviceToHost,stream),"download");
        check_cuda(cudaStreamSynchronize(stream),"sync");return out;
    }
};
struct Placed {
    DeviceArray<uint8_t> storage;          // base_padding + payload bytes
    const uint8_t* payload=nullptr;uint64_t payload_bytes=0;
    DeviceArray<int32_t> offsets32;DeviceArray<int64_t> offsets64;DeviceArray<uint8_t> validity;
    uint64_t rows=0,bit_offset=0,row_begin=0;bool narrow_ok=true;int32_t srid=0;bool postgis_srid=false;
    std::vector<uint8_t> host_payload,host_bitmap;std::vector<int64_t> host_offsets;
    Placed(uint64_t payload_size,uint64_t full_rows,uint64_t bitmap_bytes,uint64_t padding)
        :storage(padding+payload_size),offsets32(full_rows+1),offsets64(full_rows+1),validity(bitmap_bytes) {}
};
std::unique_ptr<Placed> place(const Column& column,cudaStream_t stream) {
    const uint64_t full_rows=column.records.size();expect(column.valid.size()==full_rows,"fixture shape");
    std::vector<uint8_t> payload(column.prefix_bytes,0xa5);std::vector<int64_t> offsets(full_rows+1);
    for (uint64_t i=0;i<full_rows;++i) {
        offsets[i]=int64_t(payload.size());payload.insert(payload.end(),column.records[i].begin(),column.records[i].end());
    }
    offsets[full_rows]=int64_t(payload.size());payload.insert(payload.end(),column.suffix_bytes,0x5a);
    if (!column.offsets_override.empty()) { expect(column.offsets_override.size()==full_rows+1,"offset override");offsets=column.offsets_override; }
    const uint64_t bitmap_bytes=column.bitmap ? (column.bit_offset+full_rows+7)/8 : 0;
    std::vector<uint8_t> bitmap(bitmap_bytes,0);
    for (uint64_t i=0;i<full_rows;++i)
        if (column.bitmap && column.valid[i]) bitmap[(column.bit_offset+i)/8]|=uint8_t(1u<<((column.bit_offset+i)%8));
    auto placed=std::make_unique<Placed>(payload.size(),full_rows,bitmap_bytes,column.base_padding);
    placed->srid=column.srid;placed->postgis_srid=column.postgis_srid;
    // Garbage in the misalignment pad must never be read.
    if (column.base_padding) check_cuda(cudaMemsetAsync(placed->storage.data,0xee,column.base_padding,stream),"pad");
    if (!payload.empty()) check_cuda(cudaMemcpyAsync(placed->storage.data+column.base_padding,payload.data(),payload.size(),
                                               cudaMemcpyHostToDevice,stream),"payload");
    std::vector<int32_t> narrow(full_rows+1);
    for (uint64_t i=0;i<=full_rows;++i) {
        placed->narrow_ok=placed->narrow_ok && offsets[i]>=INT32_MIN && offsets[i]<=INT32_MAX;narrow[i]=int32_t(offsets[i]);
    }
    check_cuda(cudaMemcpyAsync(placed->offsets32.data,narrow.data(),narrow.size()*4,cudaMemcpyHostToDevice,stream),"offsets32");
    check_cuda(cudaMemcpyAsync(placed->offsets64.data,offsets.data(),offsets.size()*8,cudaMemcpyHostToDevice,stream),"offsets64");
    if (bitmap_bytes) check_cuda(cudaMemcpyAsync(placed->validity.data,bitmap.data(),bitmap_bytes,cudaMemcpyHostToDevice,stream),"validity");
    placed->payload=payload.empty() ? nullptr : placed->storage.data+column.base_padding;placed->payload_bytes=payload.size();
    placed->row_begin=std::min<uint64_t>(column.slice_begin,full_rows);
    placed->rows=std::min<uint64_t>(column.slice_end,full_rows)-placed->row_begin;
    placed->bit_offset=column.bit_offset+placed->row_begin;
    check_cuda(cudaStreamSynchronize(stream),"upload");
    placed->host_payload=std::move(payload);placed->host_bitmap=std::move(bitmap);
    placed->host_offsets.assign(offsets.begin()+placed->row_begin,offsets.begin()+placed->row_begin+placed->rows+1);
    return placed;
}

wkb_oracle::Result oracle(const Placed& in,uint32_t kind,bool project_xy) {
    wkb_oracle::Column c;c.payload=in.host_payload.data();c.payload_bytes=in.host_payload.size();
    c.offsets=in.host_offsets;c.validity=in.host_bitmap;c.bit_offset=in.bit_offset;c.kind=kind;
    c.project_xy=project_xy;c.srid=in.srid;c.postgis_srid=in.postgis_srid;
    return wkb_oracle::decode(c);
}

// Mirrors the provider's orchestration in providers/cuda_cpp.cpp.
wkb_oracle::Result candidate(const Placed& in,uint32_t kind,uint32_t width,bool project_xy,cudaStream_t stream,
                             uint64_t* launches) {
    const uint64_t rows=in.rows;
    const void* offsets=width==8 ? static_cast<const void*>(in.offsets64.data+in.row_begin)
                                 : static_cast<const void*>(in.offsets32.data+in.row_begin);
    const uint8_t* validity=in.validity.count ? in.validity.data : nullptr;const bool counted=kind!=CUGEO_GEOMETRY_CUDA_POINT;
    // Exact-size allocations so memcheck sees any read past the evidence tail.
    const uint64_t counts_bytes=counted ? (rows+1)*sizeof(cugeo_geometry_cuda_cpp_wkb_counts) : 0;
    DeviceArray<uint8_t> scratch(counts_bytes+sizeof(cugeo_geometry_cuda_cpp_wkb_status));
    DeviceArray<uint8_t> row_status(rows);DeviceArray<int32_t> row_srid(rows);
    auto* counts=counted ? reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_counts*>(scratch.data) : nullptr;
    auto* status=reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_status*>(scratch.data+counts_bytes);
    check_cuda(cugeo_geometry_cuda_cpp_wkb_status_init(status,stream,launches),"status init");
    check_cuda(cugeo_geometry_cuda_cpp_wkb_scan_rows(in.payload,in.payload_bytes,offsets,width,validity,in.bit_offset,rows,kind,in.srid,in.postgis_srid ? CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID : 0,counts,status,
                                       row_status.data,row_srid.data,stream,launches),"candidate scan");
    struct { cugeo_geometry_cuda_cpp_wkb_counts totals; cugeo_geometry_cuda_cpp_wkb_status status; } evidence{};
    if (counted) {
        uint64_t bytes=0;check_cuda(cugeo_geometry_cuda_cpp_wkb_scan_scratch(rows+1,&bytes,stream),"scan size");DeviceArray<uint8_t> temp(bytes);
        check_cuda(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts,rows+1,temp.data,bytes,stream,nullptr),"scan");
        check_cuda(cudaMemcpyAsync(&evidence,counts+rows,sizeof(evidence),cudaMemcpyDeviceToHost,stream),"evidence");
    } else check_cuda(cudaMemcpyAsync(&evidence.status,status,sizeof(evidence.status),cudaMemcpyDeviceToHost,stream),"evidence");
    check_cuda(cudaStreamSynchronize(stream),"candidate phase one");
    wkb_oracle::Result out;out.family_mask=evidence.status.family_mask;out.axes_mask=evidence.status.axes_mask();
    out.srid_min=evidence.status.srid_min;out.srid_max=evidence.status.srid_max;
    out.first_point_row=evidence.status.first_point_row;out.first_region_row=evidence.status.first_region_row;
    const auto summarize=[&](wkb_oracle::Result& result) {
        uint64_t reduce_bytes=0;check_cuda(cugeo_geometry_cuda_cpp_wkb_failure_scratch(rows,&reduce_bytes,stream),"failure size");
        DeviceArray<uint8_t> reduce_temp(reduce_bytes);DeviceArray<cugeo_geometry_cuda_cpp_wkb_failures> failures(1);
        check_cuda(cugeo_geometry_cuda_cpp_wkb_summarize_failures(in.payload,offsets,width,row_status.data,rows,failures.data,
                                                    reduce_temp.data,reduce_bytes,stream,nullptr),"failure summary");
        const auto summary=failures.host(stream)[0];
        result.failed_rows=summary.failed_rows;result.first_row=summary.first_row;
        result.first_status=summary.first_status;result.first_family=summary.first_family;
        result.row_status=row_status.host(stream);result.row_srid=row_srid.host(stream);
    };
    if (kind==CUGEO_GEOMETRY_CUDA_ANY && (out.family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION)) {
        if (project_xy && out.axes_mask!=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) { out.column_rejected=true;return out; }
        out.kind=CUGEO_GEOMETRY_CUDA_WKB;
        DeviceArray<uint64_t> positions(rows+1);DeviceArray<uint8_t> states(rows),dimensions(rows),families(rows);
        check_cuda(cugeo_geometry_cuda_cpp_wkb_carrier_rows(in.payload,offsets,width,rows,row_status.data,positions.data,states.data,
                                              dimensions.data,families.data,stream,launches),"candidate storage rows");
        out.wkb_offsets=positions.host(stream);
        uint64_t total=0;
        for (auto& position:out.wkb_offsets) { const uint64_t size=position;position=total;total+=size; }
        check_cuda(cudaMemcpyAsync(positions.data,out.wkb_offsets.data(),(rows+1)*8,cudaMemcpyHostToDevice,stream),
                   "positions");
        uint64_t copy_bytes=0;
        check_cuda(cugeo_geometry_cuda_cpp_wkb_carrier_copy(in.payload,offsets,width,rows,nullptr,nullptr,nullptr,&copy_bytes,stream,
                                              nullptr,nullptr),"storage copy size");
        DeviceArray<uint8_t> copy_temp(copy_bytes),payload(total);
        check_cuda(cugeo_geometry_cuda_cpp_wkb_carrier_copy(in.payload,offsets,width,rows,positions.data,payload.data,copy_temp.data,
                                              &copy_bytes,stream,launches,nullptr),"candidate storage copy");
        out.payload=payload.host(stream);out.states=states.host(stream);out.dimensions=dimensions.host(stream);
        out.families=families.host(stream);
        summarize(out);
        return out;
    }
    uint32_t chosen=kind;
    if (kind==CUGEO_GEOMETRY_CUDA_ANY) {
        const bool points=out.family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_POINT,regions=out.family_mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
        if (points && regions) { out.column_rejected=true;return out; }
        chosen=regions ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
    }
    const bool region=chosen==CUGEO_GEOMETRY_CUDA_REGION;out.kind=chosen;
    out.parts=region ? evidence.totals.parts : 0;out.rings=region ? evidence.totals.rings : 0;
    out.vertices=region ? evidence.totals.vertices : rows;
    DeviceArray<double> coordinates(4*out.vertices);DeviceArray<uint8_t> states(rows),dimensions(rows),families(region ? rows : 0);
    DeviceArray<uint64_t> row_parts(region ? rows+1 : 0),part_rings(region ? out.parts+1 : 0),
        ring_coordinates(region ? out.rings+1 : 0),ring_sources(region ? out.rings : 0);
    if (!region) check_cuda(cugeo_geometry_cuda_cpp_wkb_decode_points(in.payload,in.payload_bytes,offsets,width,rows,
        coordinates.data,states.data,dimensions.data,row_status.data,project_xy,stream,launches),"candidate points");
    else check_cuda(cugeo_geometry_cuda_cpp_wkb_decode_regions(in.payload,in.payload_bytes,offsets,width,rows,counts,
        coordinates.data,states.data,dimensions.data,families.data,row_parts.data,part_rings.data,out.parts,
        ring_coordinates.data,out.rings,out.vertices,ring_sources.data,row_status.data,project_xy,
        cugeo_geometry_cuda::geometry::null_family(out.family_mask,3),stream,launches),
        "candidate regions");
    summarize(out);
    out.coordinates=coordinates.host(stream);out.states=states.host(stream);out.dimensions=dimensions.host(stream);
    if (region) {
        out.families=families.host(stream);out.row_parts=row_parts.host(stream);out.part_rings=part_rings.host(stream);
        out.ring_coordinates=ring_coordinates.host(stream);
    }
    return out;
}

std::string describe(const wkb_oracle::Result& d) {
    char text[384];std::snprintf(text,sizeof(text),
        "rejected=%d kind=%u family=%#x axes=%#x srid=[%d,%d] rows=%lld/%lld failed=%llu first=%llu/%u/%u parts=%llu rings=%llu vertices=%llu",
        int(d.column_rejected),d.kind,d.family_mask,d.axes_mask,d.srid_min,d.srid_max,(long long)d.first_point_row,
        (long long)d.first_region_row,(unsigned long long)d.failed_rows,
        (unsigned long long)d.first_row,d.first_status,d.first_family,(unsigned long long)d.parts,
        (unsigned long long)d.rings,(unsigned long long)d.vertices);
    return text;
}
std::string first_difference(const wkb_oracle::Result& a,const wkb_oracle::Result& b) {
    if (a.column_rejected!=b.column_rejected || a.family_mask!=b.family_mask || a.axes_mask!=b.axes_mask ||
        a.srid_min!=b.srid_min || a.srid_max!=b.srid_max || a.first_point_row!=b.first_point_row ||
        a.first_region_row!=b.first_region_row) return "column facts";
    if (a.column_rejected) return "";
    auto rows=[](const auto& x,const auto& y) -> std::string {
        if (x.size()!=y.size()) return "size "+std::to_string(x.size())+" vs "+std::to_string(y.size());
        for (size_t i=0;i<x.size();++i) if (std::memcmp(&x[i],&y[i],sizeof(x[i])))
            return "index "+std::to_string(i)+" ("+std::to_string(double(x[i]))+" vs "+std::to_string(double(y[i]))+")";
        return "";
    };
    const std::pair<const char*,std::string> checks[]={
        {"row_status",rows(a.row_status,b.row_status)},{"row_srid",rows(a.row_srid,b.row_srid)},
        {"states",rows(a.states,b.states)},{"dimensions",rows(a.dimensions,b.dimensions)},
        {"families",rows(a.families,b.families)},{"row_parts",rows(a.row_parts,b.row_parts)},
        {"part_rings",rows(a.part_rings,b.part_rings)},{"ring_coordinates",rows(a.ring_coordinates,b.ring_coordinates)},
        {"coordinates",rows(a.coordinates,b.coordinates)},{"wkb_offsets",rows(a.wkb_offsets,b.wkb_offsets)},
        {"payload",rows(a.payload,b.payload)}};
    for (auto& [name,difference]:checks) if (!difference.empty()) return std::string(name)+" "+difference;
    if (a.kind!=b.kind || a.parts!=b.parts || a.rings!=b.rings || a.vertices!=b.vertices ||
        a.failed_rows!=b.failed_rows || (a.failed_rows && (a.first_row!=b.first_row || a.first_status!=b.first_status ||
        a.first_family!=b.first_family))) return "summary";
    return "";
}

struct Tally { uint64_t cases=0,decoded=0,rejected_rows=0,column_rejected=0,vertices=0; };
Tally tally;
void compare(const std::string& name,const Column& column,uint32_t kind,cudaStream_t stream) {
    auto placed=place(column,stream);
    const auto expected=oracle(*placed,kind,false);
    for (uint32_t width:{4u,8u}) {
        if (width==4 && !placed->narrow_ok) continue;
        uint64_t launches=0;const auto actual=candidate(*placed,kind,width,false,stream,&launches);
        const auto difference=first_difference(expected,actual);
        if (!difference.empty())
            throw std::runtime_error(name+" (kind "+std::to_string(kind)+", offset width "+std::to_string(width)+"): "+
                                     difference+"; oracle {"+describe(expected)+"} device {"+describe(actual)+"}");
    }
    // CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY: identical validation, XY layout.
    {
        const auto projected=oracle(*placed,kind,true);
        uint64_t launches=0;const auto actual=candidate(*placed,kind,8,true,stream,&launches);
        const auto difference=first_difference(projected,actual);
        if (!difference.empty())
            throw std::runtime_error(name+" (kind "+std::to_string(kind)+", projected XY): "+difference+
                                     "; oracle {"+describe(projected)+"} device {"+describe(actual)+"}");
    }
    ++tally.cases;
    if (expected.column_rejected) ++tally.column_rejected;
    else if (expected.failed_rows) tally.rejected_rows+=expected.failed_rows;
    else { ++tally.decoded;tally.vertices+=expected.vertices; }
}
void all_kinds(const std::string& name,const Column& column,cudaStream_t stream) {
    for (uint32_t kind:{uint32_t(CUGEO_GEOMETRY_CUDA_POINT),uint32_t(CUGEO_GEOMETRY_CUDA_REGION),uint32_t(CUGEO_GEOMETRY_CUDA_ANY)}) compare(name,column,kind,stream);
}
Column single(const Record& record) { Column c;c.records={record};c.valid={true};return c; }

void all_placements(const std::string& name,const Column& base,uint32_t kind,cudaStream_t stream) {
    for (uint64_t padding=0;padding<8;++padding) {
        Column c=base;c.base_padding=padding;c.prefix_bytes=(padding*3)%8;c.suffix_bytes=padding%2;
        c.bit_offset=padding;compare(name+" padding "+std::to_string(padding),c,kind,stream);
    }
    Column all_valid=base;all_valid.bitmap=false;
    bool any_null=false;for (bool v:base.valid) any_null|=!v;
    if (!any_null) compare(name+" all-valid",all_valid,kind,stream);
}

// Rows finish structural walks at different depths; every warp lane,
// including the partial tail, must still reach fact reductions.
void divergent_warps(cudaStream_t stream) {
    std::mt19937_64 random(0xd1e7a2c5u);
    const Enc le{true},be{false};
    for (unsigned variant=0;variant<3;++variant) {
        Column c;const unsigned rows=variant==2 ? 1003u : 203u;
        for (unsigned i=0;i<rows;++i) {
            const unsigned shape=variant==1 ? unsigned(random()%10) : (i*37u+i/32u+variant)%10u;
            Enc e=(i&4) ? be : le;if (variant) e.dim=uint32_t(random()%4);
            bool valid=true;Record r;
            switch (shape) {
            case 0: valid=false;break;
            case 1: r={uint8_t(e.little),uint8_t(1),0};break;                           // truncated header
            case 2: r=point(e,{1,2,3,4});r[0]=7;break;                                   // invalid byte order
            case 3: r=point(e,{double(i),-double(i),1,2});break;
            case 4: {
                std::vector<Record> members;
                for (unsigned p=0;p<1+i%7;++p) members.push_back(random_polygon_body(random,member(e,(p&1)!=0),3,48));
                r=multi(6,e,members);break;
            }
            case 5: r=multi(7,e,{point(member(e,true),{1,1,1,1})});break;               // GeometryCollection
            case 6: { std::vector<V> vs;for (unsigned v=0;v<2+i%40;++v) vs.push_back({double(v),double(i),1,2});r=line(e,vs);break; }
            case 7: { Enc s=e;s.srid=4326;r=random_polygon_body(random,s,1,16);break; } // SRID mismatch
            case 8: r=multi(4,e,{point(member(e,false),{nan_,nan_,nan_,nan_}),point(member(e,true),{double(i),1,1,1})});break;
            default: r=point(e,{nan_,nan_,nan_,nan_});break;                             // EMPTY Point
            }
            c.records.push_back(valid ? r : Record{});c.valid.push_back(valid);
        }
        const std::string name="divergent warps "+std::to_string(variant);
        all_kinds(name,c,stream);
        Column shifted=c;shifted.bit_offset=3;shifted.slice_begin=5;shifted.slice_end=rows-2;
        all_kinds(name+" sliced",shifted,stream);
    }
}

void empty_members(cudaStream_t stream) {
    using empty_members_wkb::Case;
    const auto cases=empty_members_wkb::read(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR)+
                                             "/tests/geometry/fixtures/empty-members-wkb.tsv");
    const std::pair<const char*,std::vector<uint8_t> Case::*> encodings[]={
        {"ISO NDR",&Case::iso},{"EWKB NDR",&Case::ewkb},{"ISO XDR",&Case::iso_xdr},{"EWKB XDR",&Case::ewkb_xdr},
        {"EWKB SRID 4326",&Case::ewkb_srid}};
    uint64_t empty_parts=0;
    for (uint32_t dimension=CUGEO_GEOMETRY_CUDA_XY;dimension<=CUGEO_GEOMETRY_CUDA_XYZM;++dimension)
        for (const auto& [encoding,bytes]:encodings) {
            Column c;empty_members_wkb::Rows rows;
            if (bytes==&Case::ewkb_srid) c.srid=4326;
            for (const auto& member_case:cases) {
                if (member_case.dimension!=dimension || member_case.family==1) continue;
                const bool iso=bytes==&Case::iso || bytes==&Case::iso_xdr;
                c.records.push_back(member_case.*bytes);c.valid.push_back(true);
                rows.push_back(iso ? empty_members_wkb::iso_members(member_case) : member_case);
                if (rows.size()%5==2) { c.records.push_back({});c.valid.push_back(false);rows.push_back(std::nullopt); }
            }
            const empty_members_wkb::Layout want(rows);
            expect(want.empty_parts()>0,"the EMPTY-member fixture lists no EMPTY member");
            empty_parts+=want.empty_parts();
            const std::string name="PostGIS EMPTY members dimension "+std::to_string(dimension)+" "+encoding;
            for (uint32_t kind:{uint32_t(CUGEO_GEOMETRY_CUDA_REGION),uint32_t(CUGEO_GEOMETRY_CUDA_ANY)}) {
                compare(name,c,kind,stream);
                const auto got=oracle(*place(c,stream),kind,false);
                const std::string at=name+" (kind "+std::to_string(kind)+")";
                expect(got.failed_rows==0 && got.kind==CUGEO_GEOMETRY_CUDA_REGION,at+": decoded as regions");
                expect(got.row_parts==want.row_parts,at+": one part per PostGIS member");
                expect(got.part_rings==want.part_rings && got.ring_coordinates==want.ring_coordinates,
                       at+": member sequences");
                expect(got.states==want.states && got.families==want.families && got.dimensions==want.dimensions,
                       at+": row states, families and dimensions");
                expect(got.coordinates.size()==want.coordinates.size() &&
                       !std::memcmp(got.coordinates.data(),want.coordinates.data(),8*want.coordinates.size()),
                       at+": member coordinates");
            }
        }
    std::cout<<"PostGIS EMPTY-member records: "<<empty_parts<<" EMPTY members kept as ringless parts\n";
}
}

int main(int argc,char** argv) {
    // --small keeps every case shape but shrinks the bulk fixtures so the
    // compute-sanitizer runs finish in minutes.
    // --divergent runs only the divergent-warp columns (the sanitizer fixture).
    const bool small=argc>1 && !std::strcmp(argv[1],"--small");
    const bool divergent=argc>1 && !std::strcmp(argv[1],"--divergent");
    try {
        check_cuda(cudaSetDevice(0),"device");cudaStream_t stream=nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
        if (divergent) {
            divergent_warps(stream);check_cuda(cudaStreamDestroy(stream),"stream");
            std::cout<<"WKB decode differential (divergent warps): "<<tally.cases<<" cases match\n";
            return 0;
        }
        divergent_warps(stream);
        std::mt19937_64 random(0x5eed2026u);
        const Enc le{true},be{false};
        const auto square=xy({0,0,2,0,2,2,0,2,0,0});
        const auto far=polygon(be,{xy({10,10,12,10,12,12,10,12,10,10})});
        const auto mixed=multi(6,le,{far,polygon(le,{square})});

        {
            Column c;c.records={point(le,{1,1}),point(be,{10,10}),point(be,{nan_,nan_}),{}};c.valid={true,true,true,false};
            c.bit_offset=2;c.prefix_bytes=7;c.suffix_bytes=11;all_kinds("fixture points",c,stream);
            Column d;
            for (uint32_t dim:{1u,2u,3u}) for (bool little:{true,false}) {
                Enc e{little,dim};d.records.push_back(point(e,{little ? 1.0 : 10.0,little ? 1.0 : 10.0,100.0+dim,200.0+dim}));
            }
            d.records.push_back(point(Enc{true,1},{1,1,inf_,0}));d.records.push_back(point(Enc{true,3},{nan_,nan_,nan_,nan_}));
            d.records.push_back({});d.valid.assign(d.records.size(),true);d.valid.back()=false;
            all_placements("fixture dimensional points",d,CUGEO_GEOMETRY_CUDA_POINT,stream);
            Column r;r.records={polygon(le,{}),{},polygon(be,{square}),mixed};r.valid={true,false,true,true};r.bit_offset=1;
            all_placements("fixture regions",r,CUGEO_GEOMETRY_CUDA_REGION,stream);
            Column m;m.records={line(le,xy({0,0,2,2})),line(be,{}),line(Enc{false,1},with_zm(xy({0,0,2,2}),inf_)),
                line(Enc{true,2},with_zm(xy({0,2,2,0}),5)),line(Enc{false,3},with_zm(xy({1,-1,1,3}),7)),{},
                polygon(le,{square}),mixed};
            m.valid={true,true,true,true,true,false,true,true};m.bit_offset=3;m.prefix_bytes=5;m.suffix_bytes=9;
            all_placements("fixture mixed regions",m,CUGEO_GEOMETRY_CUDA_REGION,stream);compare("fixture mixed regions any",m,CUGEO_GEOMETRY_CUDA_ANY,stream);
            Column empty;all_kinds("empty column",empty,stream);
        }

        // 2. Big-endian records: all six families, both byte
        // orders, and every member order under every root order.
        {
            auto families=[&](bool little) {
                const Enc e{little};
                return std::vector<Record>{point(e,{1.25,-2.5}),line(e,xy({0,0,2,3})),polygon(e,{xy({0,0,3,0,0,3,0,0})}),
                    multi(4,e,{point(e,{1,2}),point(e,{3,4})}),
                    multi(5,e,{line(e,xy({0,0,2,3})),line(e,xy({4,5,6,7}))}),
                    multi(6,e,{polygon(e,{xy({0,0,3,0,0,3,0,0})}),polygon(e,{xy({5,5,7,5,5,7,5,5})})})};
            };
            for (bool little:{true,false}) {
                Column c;c.records=families(little);c.valid.assign(c.records.size(),true);all_kinds("six families",c,stream);
                Column regions=c;regions.records.erase(regions.records.begin());regions.valid.pop_back();
                all_placements("five region families",regions,CUGEO_GEOMETRY_CUDA_REGION,stream);
            }
            for (uint32_t family:{4u,5u,6u}) for (bool root:{true,false}) for (bool first:{true,false}) for (bool second:{true,false}) {
                auto child=[&](bool little) {
                    const Enc e{little};
                    return family==4 ? point(e,{1.25,-2.5}) : family==5 ? line(e,xy({0,0,2,3})) : polygon(e,{xy({0,0,3,0,0,3,0,0})});
                };
                compare("member order "+std::to_string(family)+std::to_string(root)+std::to_string(first)+std::to_string(second),
                        single(multi(family,Enc{root},{child(first),child(second)})),CUGEO_GEOMETRY_CUDA_REGION,stream);
            }
            // IEEE-754 bit patterns survive decode (signed zero, subnormal, NaN payloads in Z/M).
            Column bits;
            for (bool little:{true,false}) {
                double neg_zero=-0.0,subnormal=std::numeric_limits<double>::denorm_min();uint64_t payload_bits=0x7ff8000000001234ull;
                double tagged;std::memcpy(&tagged,&payload_bits,8);
                bits.records.push_back(point(Enc{little,3},{neg_zero,subnormal,tagged,-tagged}));
                bits.records.push_back(line(Enc{little,1},{{neg_zero,1,tagged,0},{subnormal,2,-0.0,0}}));
            }
            bits.valid.assign(bits.records.size(),true);
            Column bit_points=bits;bit_points.records={bits.records[0],bits.records[2]};bit_points.valid={true,true};
            compare("ieee bits points",bit_points,CUGEO_GEOMETRY_CUDA_POINT,stream);
            Column bit_lines=bits;bit_lines.records={bits.records[1],bits.records[3]};bit_lines.valid={true,true};
            compare("ieee bits lines",bit_lines,CUGEO_GEOMETRY_CUDA_REGION,stream);
            // Root, nested empty and NULL records.
            const Record empty_point=point(be,{nan_,nan_});
            Column empties;empties.records={empty_point,line(be,{}),polygon(be,{}),multi(4,be,{empty_point,point(le,{1.25,-2.5})}),
                multi(5,be,{line(le,{}),line(be,xy({0,0,2,3}))}),multi(6,be,{polygon(le,{}),polygon(be,{xy({0,0,3,0,0,3,0,0})})}),
                multi(4,be,{}),multi(5,be,{}),multi(6,be,{}),{}};
            empties.valid.assign(empties.records.size(),true);empties.valid.back()=false;
            Column region_empties=empties;region_empties.records.erase(region_empties.records.begin());region_empties.valid.erase(region_empties.valid.begin());
            all_placements("nested empties",region_empties,CUGEO_GEOMETRY_CUDA_REGION,stream);
            compare("nested empties any",empties,CUGEO_GEOMETRY_CUDA_ANY,stream);
        }

        // 3. Z/M/ZM and EWKB SRID for every family and encoding.
        {
            Column c;
            for (uint32_t dim=0;dim<4;++dim) for (bool ewkb:{false,true}) for (int64_t srid:{int64_t(-1),int64_t(4326)}) {
                if (srid>=0 && !ewkb) continue;
                for (bool little:{true,false}) {
                    Enc e{little,dim,ewkb,srid};
                    c.records.push_back(line(e,with_zm(xy({0,0,1,1,2,0}),dim)));
                    c.records.push_back(polygon(e,{with_zm(square,10.0*dim)}));
                    c.records.push_back(multi(4,e,{point(member(e,!little),{1,2,3,4}),point(member(e,little),{5,6,7,8})}));
                    c.records.push_back(multi(5,e,{line(member(e,little),with_zm(xy({0,0,5,5}),1)),line(member(e,!little),{})}));
                    c.records.push_back(multi(6,e,{polygon(member(e,!little),{with_zm(square,2)})}));
                }
            }
            c.valid.assign(c.records.size(),true);c.srid=4326;
            all_placements("dimensional region families",c,CUGEO_GEOMETRY_CUDA_REGION,stream);
            compare("dimensional region families any",c,CUGEO_GEOMETRY_CUDA_ANY,stream);
            // The same records under column SRID 0: every EWKB 4326 row is SRID_MISMATCH.
            c.srid=0;compare("dimensional region families srid 0",c,CUGEO_GEOMETRY_CUDA_REGION,stream);
            c.srid=4326;c.postgis_srid=true;compare("dimensional region families postgis srid 4326",c,CUGEO_GEOMETRY_CUDA_REGION,stream);
            compare("dimensional region families postgis srid 4326 any",c,CUGEO_GEOMETRY_CUDA_ANY,stream);
            c.srid=0;compare("dimensional region families postgis srid 0",c,CUGEO_GEOMETRY_CUDA_REGION,stream);
            Column p;
            for (uint32_t dim=0;dim<4;++dim) for (bool ewkb:{false,true}) for (int64_t srid:{int64_t(-1),int64_t(0),int64_t(3857),int64_t(-5)}) {
                if (srid!=-1 && !ewkb) continue;
                Enc e{bool(dim&1),dim,ewkb,srid==-5 ? int64_t(uint32_t(-5)) : srid};p.records.push_back(point(e,{1,2,3,4}));
            }
            p.valid.assign(p.records.size(),true);all_placements("dimensional points",p,CUGEO_GEOMETRY_CUDA_POINT,stream);
            compare("dimensional points any",p,CUGEO_GEOMETRY_CUDA_ANY,stream);
            p.srid=3857;compare("dimensional points srid 3857",p,CUGEO_GEOMETRY_CUDA_POINT,stream);
            p.postgis_srid=true;compare("dimensional points postgis srid 3857",p,CUGEO_GEOMETRY_CUDA_POINT,stream);
            p.srid=0;compare("dimensional points postgis srid 0",p,CUGEO_GEOMETRY_CUDA_POINT,stream);
            // Mixed ISO/EWKB encodings: the SRID flag over ISO codes, and ISO
            // members of EWKB multis (and the reverse) stating the same dimension.
            Column mixed;mixed.srid=4326;
            for (uint32_t dim=0;dim<4;++dim) for (bool little:{true,false}) {
                const Enc iso{little,dim},ewkb{little,dim,true},iso_srid{little,dim,false,4326,true};
                mixed.records.push_back(point(iso_srid,{1,2,3,4}));
                mixed.records.push_back(multi(4,Enc{little,dim,true,4326},{point(iso,{1,2,3,4}),point(ewkb,{5,6,7,8})}));
                mixed.records.push_back(multi(5,iso,{line(ewkb,with_zm(xy({0,0,1,1}),2)),line(iso,with_zm(xy({2,2,3,3}),3))}));
                mixed.records.push_back(multi(6,iso_srid,{polygon(ewkb,{with_zm(square,1)})}));
                // Z/M flags over an ISO Z/M code restate the dimension.
                if (dim) { Record r{uint8_t(little)};u32(r,(1u+1000u*dim)|0x80000000u,little);r.resize(5+8*(2+dim));
                           mixed.records.push_back(r); }
            }
            mixed.valid.assign(mixed.records.size(),true);
            all_kinds("mixed ISO/EWKB encodings",mixed,stream);
        }

        // 4. Mixed byte order between the root and nested parts.
        const auto hole_be=polygon(be,{xy({0,0,8,0,8,8,0,8,0,0}),xy({1,1,2,1,2,2,1,2,1,1})});
        const auto hole_le=polygon(le,{xy({20,20,28,20,28,28,20,28,20,20}),xy({21,21,22,21,22,22,21,22,21,21})});
        const auto nested_le=multi(6,le,{hole_be,hole_le,polygon(be,{}),far,polygon(le,{square})});
        const auto nested_be=multi(6,be,{hole_le,polygon(le,{}),hole_be,polygon(le,{square})});
        {
            Column c;c.records={nested_le,nested_be,hole_be,hole_le,multi(6,le,{polygon(be,{}),polygon(le,{})}),multi(6,be,{})};
            c.valid=std::vector<bool>(c.records.size(),true);all_placements("mixed endian nesting",c,CUGEO_GEOMETRY_CUDA_REGION,stream);
        }

        // 5. Empty rings/polygons/linestrings mixed with NULL rows whose spans hold garbage.
        {
            Column c;Record garbage(37);for (auto& b:garbage) b=uint8_t(random());
            c.records={polygon(le,{}),garbage,multi(6,be,{}),line(le,{}),line(Enc{false,3},{}),
                multi(6,le,{polygon(le,{}),polygon(be,{})}),garbage,point(le,{nan_,nan_})};
            c.valid={true,false,true,true,true,true,false,false};all_placements("empties and garbage nulls",c,CUGEO_GEOMETRY_CUDA_REGION,stream);
            Column p;p.records={point(le,{nan_,nan_}),garbage,point(Enc{false,3},{nan_,nan_,nan_,nan_}),point(be,{-0.0,0.0})};
            p.valid={true,false,true,true};all_placements("point empties",p,CUGEO_GEOMETRY_CUDA_POINT,stream);
        }

        // 6. Bulk shapes: thousands of members, a ~1M-vertex ring, long Z/ZM lines.
        {
            std::vector<Record> children,points;
            for (unsigned i=0;i<(small ? 300u : 3000u);++i) {
                children.push_back(random_polygon_body(random,Enc{bool(i&1)},2,24));
                points.push_back(point(Enc{bool(i%3)},{double(i),-double(i)}));
            }
            Column c;c.records={multi(6,le,children),polygon(be,{square}),multi(6,be,children),multi(4,be,points)};
            c.valid={true,true,true,true};all_placements("3000-member multis",c,CUGEO_GEOMETRY_CUDA_REGION,stream);
            Column huge;const uint32_t huge_vertices=small ? 1u<<14 : 1u<<20;
            huge.records={polygon(le,{ring(random,huge_vertices,0,0,50)}),polygon(Enc{false,3},{ring(random,huge_vertices+3,5,5,40)})};
            huge.valid={true,true};compare("1M-vertex rings",huge,CUGEO_GEOMETRY_CUDA_REGION,stream);
            huge.base_padding=3;huge.prefix_bytes=1;compare("1M-vertex rings misaligned",huge,CUGEO_GEOMETRY_CUDA_REGION,stream);
            std::vector<V> long_line;for (uint32_t i=0;i<(small ? 3000u : 300000u);++i) long_line.push_back({double(i),-double(i),0.5*i,-0.5*i});
            Column lines;lines.records={line(Enc{false,3},long_line),line(Enc{true,1},long_line),
                multi(5,Enc{true,2},{line(Enc{false,2},long_line),line(Enc{true,2},long_line)})};lines.valid={true,true,true};
            all_placements("300K-vertex Z/M/ZM lines",lines,CUGEO_GEOMETRY_CUDA_REGION,stream);
        }

        // 7. Large random mixed columns across alignments, bit offsets and slices.
        {
            Column c;for (unsigned i=0;i<(small ? 2000u : 20000u);++i) { c.records.push_back(random_region(random));c.valid.push_back(random()%11!=0); }
            all_placements("random regions",c,CUGEO_GEOMETRY_CUDA_REGION,stream);compare("random regions any",c,CUGEO_GEOMETRY_CUDA_ANY,stream);
            const std::vector<std::pair<uint64_t,uint64_t>> slices={{1,small ? 1999u : 19999u},{777,778},{1500,1500},{small ? 1234u : 12345u,small ? 2000u : 20000u}};
            for (auto [begin,end]:slices) {
                Column s=c;s.slice_begin=begin;s.slice_end=end;s.bit_offset=5;s.base_padding=begin%8;
                compare("random regions slice "+std::to_string(begin)+".."+std::to_string(end),s,CUGEO_GEOMETRY_CUDA_REGION,stream);
            }
            Column p;for (unsigned i=0;i<(small ? 5000u : 50000u);++i) { p.records.push_back(random_point(random));p.valid.push_back(random()%7!=0); }
            all_placements("random points",p,CUGEO_GEOMETRY_CUDA_POINT,stream);compare("random points any",p,CUGEO_GEOMETRY_CUDA_ANY,stream);
            Column s=p;s.slice_begin=333;s.slice_end=small ? 4444u : 44444u;s.bit_offset=6;compare("random points slice",s,CUGEO_GEOMETRY_CUDA_POINT,stream);
            // Random records with one byte mutated: every row status class, per row.
            Column mutated=c;
            for (auto& record:mutated.records) if (!record.empty() && random()%3==0) {
                const uint8_t values[]={0,1,2,3,4,5,6,7,0x20,0x40,0x80,0xe0,0xff};
                record[random()%record.size()]=values[random()%13];
                if (random()%9==0) record.pop_back();
                if (random()%13==0) record.push_back(0);
            }
            all_kinds("random mutated regions",mutated,stream);
            Column mutated_points=p;
            for (auto& record:mutated_points.records) if (random()%3==0) record[random()%record.size()]^=uint8_t(1u<<(random()%8));
            all_kinds("random mutated points",mutated_points,stream);
        }

        // 8. Truncation at every byte boundary, trailing bytes and byte mutation, per shape.
        {
            const std::vector<std::pair<Record,uint32_t>> shapes={
                {nested_le,CUGEO_GEOMETRY_CUDA_REGION},{nested_be,CUGEO_GEOMETRY_CUDA_REGION},{hole_be,CUGEO_GEOMETRY_CUDA_REGION},
                {line(Enc{false,3},with_zm(xy({0,0,1,1,2,2}),1)),CUGEO_GEOMETRY_CUDA_REGION},{line(le,xy({0,0,5,5})),CUGEO_GEOMETRY_CUDA_REGION},
                {multi(4,Enc{false,1,true,4326},{point(Enc{true,1,true},{1,2,3,0}),point(Enc{false,1,true},{4,5,6,0})}),CUGEO_GEOMETRY_CUDA_REGION},
                {multi(5,Enc{true,2},{line(Enc{false,2},with_zm(xy({0,0,1,1}),3)),line(Enc{true,2},{})}),CUGEO_GEOMETRY_CUDA_REGION},
                {point(Enc{false,3},{1,2,3,4}),CUGEO_GEOMETRY_CUDA_POINT},{point(le,{1,2}),CUGEO_GEOMETRY_CUDA_POINT},
                {point(Enc{true,0,true,4326},{1,2}),CUGEO_GEOMETRY_CUDA_POINT}};
            for (size_t s=0;s<shapes.size();++s) {
                const auto& [record,kind]=shapes[s];
                for (size_t length=0;length<=record.size();++length) {
                    Record cut(record.begin(),record.begin()+length);
                    Column c;c.records={kind==CUGEO_GEOMETRY_CUDA_REGION ? polygon(le,{square}) : point(le,{1,1}),cut,cut};c.valid={true,true,false};
                    compare("truncate shape "+std::to_string(s)+" at "+std::to_string(length),c,kind,stream);
                }
                Record trailing=record;trailing.push_back(0);
                compare("trailing shape "+std::to_string(s),single(trailing),kind,stream);
                for (size_t at=0;at<record.size();at+=(small && record.size()>64) ? 7 : 1)
                    for (uint8_t value:{uint8_t{0},uint8_t{1},uint8_t{2},uint8_t{3},uint8_t{6},uint8_t{7},uint8_t{0x20},uint8_t{0xe0},uint8_t{0xff}}) {
                        if (record[at]==value) continue;Record mutated=record;mutated[at]=value;
                        Column c;c.records={kind==CUGEO_GEOMETRY_CUDA_REGION ? polygon(le,{square}) : point(le,{1,1}),mutated};c.valid={true,true};
                        compare("mutate shape "+std::to_string(s)+" byte "+std::to_string(at),c,kind,stream);
                    }
                all_kinds("cross kind shape "+std::to_string(s),single(record),stream);
            }
        }

        // 9. Coordinate and closure failures, several failing rows per column.
        {
            const std::vector<Record> bad={
                polygon(le,{xy({nan_,0,2,0,2,2,0,2,nan_,0})}),polygon(be,{xy({0,0,inf_,0,2,2,0,2,0,0})}),
                polygon(le,{xy({0,0,2,0,2,2,0,2,0,-inf_})}),polygon(be,{xy({0,0,2,0,2,2,0,2,1,1})}),
                polygon(le,{xy({-0.0,0,2,0,2,2,0,2,0.0,-0.0})}),line(le,xy({0,0,nan_,nan_})),
                line(Enc{false,3},with_zm(xy({1,1,2,2}),nan_)),multi(6,be,{hole_le,polygon(le,{xy({0,0,1,0,1,1,0,1,0,0.5})})}),
                multi(4,le,{point(le,{1,nan_}),point(be,{2,2})}),multi(4,be,{point(Enc{true,1},{nan_,nan_,1,0})}),
                multi(5,le,{line(le,xy({0,0,1,1})),line(be,xy({inf_,0,1,1}))}),
                polygon(le,{xy({0,0,2,0,inf_,2,0,2,1,1})})};
            for (size_t i=0;i<bad.size();++i) {
                Column c;c.records={polygon(le,{square}),bad[i],nested_le,bad[(i+3)%bad.size()]};c.valid={true,true,true,true};
                all_placements("coordinate case "+std::to_string(i),c,CUGEO_GEOMETRY_CUDA_REGION,stream);
                c.valid={true,false,true,true};compare("coordinate case null "+std::to_string(i),c,CUGEO_GEOMETRY_CUDA_REGION,stream);
            }
            Column p;p.records={point(le,{1,1}),point(be,{inf_,0}),point(le,{nan_,1}),point(Enc{false,1},{nan_,nan_,2,0}),
                point(Enc{true,2},{nan_,nan_,0,nan_}),point(Enc{true,3},{nan_,nan_,nan_,0})};p.valid.assign(6,true);
            all_placements("point coordinate failures",p,CUGEO_GEOMETRY_CUDA_POINT,stream);
        }

        // 10. One record per decline status, each in a column of valid rows,
        // under every kind.
        {
            const std::vector<Record> statuses={
                [] { Record r{2};u32(r,1,true);r.resize(21);return r; }(),                      // byte order
                [&] { auto r=point(be,{1,2});r.pop_back();return r; }(),                        // truncated
                [] { Record r{0};u32(r,2,false);u32(r,0xffffffffu,false);return r; }(),         // count
                [] { Record r{0};u32(r,0x80000000u|1001u,false);r.resize(29);return r; }(),     // dimension encoding
                [] { Record r{0};u32(r,7,false);u32(r,0,false);return r; }(),                   // GeometryCollection
                [] { Record r{1};u32(r,0x20000007u,true);u32(r,4326,true);u32(r,0,true);return r; }(),
                [] { Record r{0};u32(r,8,false);return r; }(),                                  // unsupported family
                [] { Record r{1};u32(r,1017,true);return r; }(),                                // Triangle Z
                multi(4,be,{line(le,xy({0,0,1,1}))}),                                           // member family
                multi(6,Enc{true,1},{polygon(le,{square})}),                                    // member dimension
                multi(6,Enc{true,0,true,4326},{polygon(Enc{true,0,true,4326},{square})}),       // member SRID
                [&] { auto r=point(be,{1,2});r.push_back(0);return r; }(),                      // trailing
                line(be,xy({1,2})),                                                             // one-point line
                polygon(le,{xy({0,0,1,1,0,0})}),                                                // short ring
                multi(5,le,{line(be,xy({1,2}))}),                                               // one-point member
                polygon(le,{xy({0,0,2,0,2,2,0,2,1,1})}),                                        // open ring
                point(le,{inf_,1}),                                                             // non-finite
                point(le,{nan_,nan_}),polygon(le,{square}),
                [] { Record r{1};u32(r,3,true);u32(r,1,true);u32(r,0x80000000u,true);return r; }(),   // ring count
                [] { Record r{1};u32(r,6,true);u32(r,1,true);r.push_back(1);u32(r,3,true);u32(r,0x80000001u,true);return r; }(),
                [] { Record r{0};u32(r,4,false);u32(r,0x7fffffffu,false);return r; }(),         // truncated, not overflow
                point(Enc{true,0,true,3857},{1,2}),                                             // SRID mismatch
                polygon(Enc{false,1,false,3857,true},{with_zm(square,0)}),                     // ISO + SRID mismatch
                multi(4,le,{point(le,{nan_,1}),point(le,{1,1})}),                               // partially NaN member
                multi(4,be,{point(le,{1,1}),point(be,{-inf_,1})})};                             // infinite member
            for (size_t i=0;i<statuses.size();++i) {
                Column c;c.records={point(le,{0,0}),statuses[i],multi(4,le,{point(le,{1,1})}),statuses[i],{}};
                c.valid={true,true,true,i%2==0,false};all_kinds("status case "+std::to_string(i),c,stream);
                Column alone=single(statuses[i]);all_kinds("status alone "+std::to_string(i),alone,stream);
            }
            Column all;all.records=statuses;all.valid.assign(statuses.size(),true);all_kinds("every status",all,stream);
        }

        {
            const Enc z{true,1},srid{false,0,true,0};
            const std::vector<Record> collections={
                multi(7,le,{point(le,{1,2}),multi(7,be,{line(le,xy({0,0,1,1})),polygon(be,{square})}),
                            multi(6,le,{polygon(le,{square})}),point(le,{nan_,nan_})}),
                multi(7,srid,{multi(4,member(srid,true),{point(member(srid,true),{nan_,nan_})}),
                              line(member(srid,false),{})}),
                multi(7,z,{point(z,{1,2,3,0}),polygon(z,{with_zm(square,5)})}),
                multi(7,le,{multi(7,le,{polygon(le,{xy({0,0,2,0,2,2,0,2,1,1})})})}),           // open ring
                multi(7,le,{line(le,xy({0,0,inf_,1}))}),                                        // non-finite
                multi(7,le,{multi(7,le,{point(le,{nan_,1})})}),                                 // partially NaN
                multi(7,le,{multi(5,le,{point(le,{1,1})})}),                                    // member family
                multi(7,le,{point(z,{1,2,3,0})}),                                               // member dimension
                [&] { auto r=multi(7,le,{point(le,{1,2})});r.pop_back();return r; }(),          // truncated
                [&] { auto r=multi(7,le,{point(le,{1,2})});r.push_back(0);return r; }()};       // trailing
            for (size_t i=0;i<collections.size();++i) {
                Column c;c.records={polygon(le,{square}),collections[i],point(be,{1,2}),{}};
                c.valid={true,true,true,false};all_kinds("collection case "+std::to_string(i),c,stream);
                Column alone=single(collections[i]);all_kinds("collection alone "+std::to_string(i),alone,stream);
            }
            Column all;all.records=collections;all.valid.assign(collections.size(),true);
            all_kinds("every collection",all,stream);
        }

        // 12. Invalid offsets, including on NULL rows.
        {
            const int64_t length=int64_t(polygon(le,{square}).size());
            const std::vector<std::vector<int64_t>> cases={{0,-1,length},{0,length,length-1},{0,length,1000},{0,0,length},{-5,0,length}};
            for (const auto& offsets:cases) {
                Column c;c.records={polygon(le,{square}),polygon(be,{square})};c.valid={true,false};
                c.offsets_override={0,length,2*length};
                c.offsets_override[0]=offsets[0];c.offsets_override[1]=offsets[1];c.offsets_override[2]=offsets[2];
                all_kinds("offsets "+std::to_string(offsets[0])+","+std::to_string(offsets[1])+","+std::to_string(offsets[2]),c,stream);
            }
        }

        empty_members(stream);
        check_cuda(cudaStreamDestroy(stream),"stream");
        std::cout<<"WKB decode differential: "<<tally.cases<<" cases ("<<tally.decoded<<" decoded columns, "
                 <<tally.rejected_rows<<" rejected rows, "<<tally.column_rejected<<" column rejections, "<<tally.vertices
                 <<" vertices) match the host row-serial oracle for int32 and int64 offsets\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
    return 0;
}
