// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void expect(bool value,const std::string& message) { if (!value) throw std::runtime_error(message); }
void cuda(cudaError_t status) { if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
using Record=std::vector<uint8_t>;
const double nan_=std::numeric_limits<double>::quiet_NaN(),inf_=std::numeric_limits<double>::infinity();

// ---- builders ---------------------------------------------------------------
struct Enc { bool little=true; uint32_t dim=CUGEO_GEOMETRY_CUDA_XY; bool ewkb=false; int64_t srid=-1; };
void u32(Record& out,uint32_t value,bool little) {
    for (unsigned i=0;i<4;++i) out.push_back(uint8_t(value>>(8*(little ? i : 3-i))));
}
void f64(Record& out,double value,bool little) {
    uint64_t bits=0;std::memcpy(&bits,&value,8);
    for (unsigned i=0;i<8;++i) out.push_back(uint8_t(bits>>(8*(little ? i : 7-i))));
}
uint32_t type_word(uint32_t family,const Enc& e) {
    if (e.ewkb || e.srid>=0)
        return family|((e.dim&1u) ? 0x80000000u : 0u)|((e.dim&2u) ? 0x40000000u : 0u)|(e.srid>=0 ? 0x20000000u : 0u);
    return family+1000u*e.dim;
}
Record head(uint32_t family,const Enc& e) {
    Record out{uint8_t(e.little)};u32(out,type_word(family,e),e.little);
    if (e.srid>=0) u32(out,uint32_t(e.srid),e.little);
    return out;
}
unsigned axes(const Enc& e) { return 2u+(e.dim&1u)+(e.dim>>1); }
void vertex(Record& out,const Enc& e,double x,double y) {
    f64(out,x,e.little);f64(out,y,e.little);for (unsigned a=2;a<axes(e);++a) f64(out,x+10*a,e.little);
}
Record point(const Enc& e,double x,double y) {
    Record out=head(1,e);f64(out,x,e.little);f64(out,y,e.little);
    for (unsigned a=2;a<axes(e);++a) f64(out,std::isnan(x) && std::isnan(y) ? nan_ : 5.0*a,e.little);
    return out;
}
// A Point with explicit Z/M ordinates (absent axes are skipped).
Record point_zm(const Enc& e,double x,double y,double z,double m) {
    Record out=head(1,e);f64(out,x,e.little);f64(out,y,e.little);
    if (e.dim&1u) f64(out,z,e.little);
    if (e.dim&2u) f64(out,m,e.little);
    return out;
}
Record line(const Enc& e,uint32_t n) {
    Record out=head(2,e);u32(out,n,e.little);for (uint32_t i=0;i<n;++i) vertex(out,e,i,2.0*i);return out;
}
// rings[i] points per ring (closed squares-ish; first==last).
Record polygon(const Enc& e,const std::vector<uint32_t>& rings,bool close=true) {
    Record out=head(3,e);u32(out,uint32_t(rings.size()),e.little);
    for (auto n:rings) {
        u32(out,n,e.little);
        for (uint32_t i=0;i<n;++i) {
            const bool last=i+1==n;const double t=last && close ? 0 : double(i);
            vertex(out,e,std::cos(t)+t,std::sin(t)*t);
        }
    }
    return out;
}
Record multi(uint32_t family,const Enc& e,const std::vector<Record>& members) {
    Record out=head(family,e);u32(out,uint32_t(members.size()),e.little);
    for (auto& m:members) out.insert(out.end(),m.begin(),m.end());
    return out;
}
Enc member(Enc e,bool little) { e.little=little;e.srid=-1;return e; }

// ---- independent recursive oracle --------------------------------------------
struct Expected { uint8_t status=0,state=CUGEO_GEOMETRY_CUDA_NULL,family=0; int32_t srid=0; bool admitted=false,nonempty=false; };
struct Parser {
    const uint8_t* p;size_t end;
    uint32_t word(size_t at,bool little) const {
        uint32_t v=0;for (unsigned i=0;i<4;++i) v|=uint32_t(p[at+i])<<(8*(little ? i : 3-i));return v;
    }
    uint64_t bits(size_t at,bool little) const {
        uint64_t v=0;for (unsigned i=0;i<8;++i) v|=uint64_t(p[at+i])<<(8*(little ? i : 7-i));return v;
    }
    double real(size_t at,bool little) const { const uint64_t b=bits(at,little);double d;std::memcpy(&d,&b,8);return d; }
    // Type word -> {status, family, dimension, srid bytes}.
    struct Type { uint8_t status; uint32_t family,dim,srid_bytes; };
    static Type type(uint32_t t) {
        const uint32_t srid=(t&0x20000000u) ? 4 : 0,base=t&0x1fffffffu;
        if (base>=1000 && base<4000) {
            if (t&0xc0000000u) return {CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION,0,0,0};
            if (base%1000<1 || base%1000>7) return {CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY,0,0,0};
            return {0,base%1000,base/1000,srid};
        }
        if (base<1 || base>7) return {CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY,0,0,0};
        return {0,base,(t>>31)|(((t>>30)&1u)<<1),srid};
    }
    uint8_t failure=0;bool unclosed=false,nonempty=false,mixed=false;uint32_t root_dim=0;bool root_little=true;
    bool fail(uint8_t s) { failure=s;return false; }
    // The body of a geometry of `family` at `at` (after its header).
    bool body(size_t& at,uint32_t family,bool little,unsigned dim) {
        const size_t stride=8*(2+(dim&1)+(dim>>1));
        auto count=[&](uint32_t& n) {
            if (end-at<4) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
            n=word(at,little);at+=4;
            return n>0x7fffffffu ? fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW) : true;
        };
        uint32_t n=0;
        if (family==1) {
            if (end-at<stride) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
            // The pinned reference treats a Point as EMPTY when X and Y are NaN, regardless of Z and M.
            nonempty|=!(std::isnan(real(at,little)) && std::isnan(real(at+8,little)));at+=stride;return true;
        }
        if (!count(n)) return false;
        if (family==2) {
            if (n==1) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS);
            if (uint64_t(n)*stride>end-at) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
            at+=n*stride;nonempty|=n>0;return true;
        }
        if (family==3) {
            for (uint32_t r=0;r<n;++r) {
                uint32_t k=0;if (!count(k)) return false;
                if (k<4) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS);
                if (uint64_t(k)*stride>end-at) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
                const size_t last=at+(k-1)*stride;
                for (unsigned a=0;a<2;++a)
                    if (bits(at+8*a,little)!=bits(last+8*a,little))
                        unclosed=true;
                at+=k*stride;
            }
            nonempty|=n>0;return true;
        }
        for (uint32_t m=0;m<n;++m) if (!child(at,family==7 ? 0u : family-3)) return false;
        return true;
    }
    bool child(size_t& at,uint32_t required) {
        if (end-at<5) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
        const uint8_t order=p[at];if (order>1) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER);
        const Type t=type(word(at+1,order));
        if (t.status) return fail(t.status);
        if (required && t.family!=required) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH);
        if (t.srid_bytes) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID);
        if (t.dim!=root_dim) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH);
        mixed|=(order!=0)!=root_little;at+=5;
        return body(at,t.family,order,t.dim);
    }
};
// The SRID PostGIS stores: nonpositive is 0; above 999999 it folds to
// 999000 + srid % 999.
int32_t clamp_srid(int32_t srid) { return srid<=0 ? 0 : srid>999999 ? 998999+1+srid%999 : srid; }
Expected oracle(const Record& r,bool valid,int32_t column_srid,bool explicit_label=false,bool postgis=false,
                bool record=false) {
    Expected out;
    if (!valid) { out.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL;return out; }
    if (r.size()<5) { out.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;return out; }
    Parser parser{r.data(),r.size()};
    if (r[0]>1) { out.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER;return out; }
    const bool little=r[0];const auto t=Parser::type(parser.word(1,little));
    if (t.status) { out.status=t.status;return out; }
    size_t at=5;
    if (r.size()-at<t.srid_bytes) { out.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;return out; }
    int32_t srid=explicit_label ? column_srid : t.srid_bytes ? int32_t(parser.word(5,little)) : postgis || record ? 0 : column_srid;at+=t.srid_bytes;
    if (record) srid=clamp_srid(srid);
    parser.root_dim=t.dim;parser.root_little=little;
    if (!parser.body(at,t.family,little,t.dim)) { out.status=parser.failure;return out; }
    if (at!=r.size()) { out.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES;return out; }
    out.family=uint8_t(t.family);out.srid=srid;
    if (!record && srid!=column_srid) { out.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH;out.family=0;return out; }
    out.admitted=true;out.nonempty=parser.nonempty;
    if (parser.unclosed) { out.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED;return out; }
    out.status=parser.mixed ? CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN : little ? CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN : CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN;
    out.state=parser.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
    return out;
}

// ---- device run ------------------------------------------------------------------
struct Column { std::vector<Record> records; std::vector<bool> valid; int32_t srid=0;uint32_t flags=0; };
template<class T> struct Device {
    T* data=nullptr;size_t n=0;
    explicit Device(size_t count):n(count) { if (n) cuda(cudaMalloc(&data,n*sizeof(T))); }
    ~Device() { if (data) cudaFree(data); }
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
};
struct Tally { uint64_t cases=0,rows=0,empty=0,nonempty=0,failed=0,admitted=0,collections=0; } tally;
bool admit_mode=false;
cugeo_geometry_cuda_status expected_status(uint8_t first) {
    if (first==CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH) return CUGEO_GEOMETRY_CUDA_CRS_MISMATCH;
    if (first==CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION || first==CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY ||
        first==CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID) return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
    return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
}
cugeo_geometry_cuda_stats run(cugeo_geometry_cuda_context* context,const std::string& name,const Column& column,cudaStream_t stream,
                uint64_t bit_offset=0,bool wide=false) {
    const uint64_t rows=column.records.size();
    std::vector<uint8_t> payload;std::vector<int64_t> offsets{0};
    for (auto& r:column.records) { payload.insert(payload.end(),r.begin(),r.end());offsets.push_back(int64_t(payload.size())); }
    std::vector<int32_t> narrow(offsets.begin(),offsets.end());
    std::vector<uint8_t> bitmap((bit_offset+rows+7)/8+1,0);
    for (uint64_t i=0;i<rows;++i) if (column.valid[i]) bitmap[(bit_offset+i)/8]|=uint8_t(1u<<((bit_offset+i)%8));
    Device<uint8_t> d_payload(payload.size()),d_bitmap(bitmap.size()),status(rows),states(rows),families(rows);
    Device<int64_t> d_wide(offsets.size());Device<int32_t> d_narrow(narrow.size()),srids(rows);
    // Inputs and poisoned outputs are written on the producer stream: a pageable
    // cudaMemcpy may return before its DMA lands, cudaMemset of device memory
    // is asynchronous, and the legacy stream orders neither before it.
    if (!payload.empty())
        cuda(cudaMemcpyAsync(d_payload.data,payload.data(),payload.size(),cudaMemcpyHostToDevice,stream));
    cuda(cudaMemcpyAsync(d_bitmap.data,bitmap.data(),bitmap.size(),cudaMemcpyHostToDevice,stream));
    cuda(cudaMemcpyAsync(d_wide.data,offsets.data(),offsets.size()*8,cudaMemcpyHostToDevice,stream));
    cuda(cudaMemcpyAsync(d_narrow.data,narrow.data(),narrow.size()*4,cudaMemcpyHostToDevice,stream));
    // Poison the outputs: every row must be written.
    if (rows) { cuda(cudaMemsetAsync(states.data,0xee,rows,stream));cuda(cudaMemsetAsync(families.data,0xee,rows,stream)); }

    cugeo_geometry_cuda_cuda_wkb_column_desc in=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    in.kind=CUGEO_GEOMETRY_CUDA_ANY;in.rows=rows;in.payload=d_payload.data;in.payload_bytes=payload.size();
    in.flags=column.flags|(wide ? CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 : 0)|(admit_mode ? CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED : 0);
    in.offsets=wide ? reinterpret_cast<const int32_t*>(d_wide.data) : d_narrow.data;
    in.offsets_bytes=(rows+1)*(wide ? 8 : 4);
    in.validity=d_bitmap.data;in.validity_bytes=bitmap.size();in.validity_bit_offset=bit_offset;
    in.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    in.identity.hi=in.identity.assurance_hi=7;in.identity.lo=in.identity.assurance_lo=8;
    in.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;in.identity.srid=column.srid;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    expect(!cugeo_geometry_cuda_context_cuda_identity(context,&in.cuda_context,&in.device_ordinal,&d),"identity");
    in.producer_stream=stream;in.row_status=status.data;in.row_status_bytes=rows;
    in.row_srid=srids.data;in.row_srid_bytes=rows*4;
    cugeo_geometry_cuda_cuda_wkb_decode_report report=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);in.report=&report;
    cugeo_geometry_cuda_cuda_wkb_states_desc out=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_states_desc);
    out.row_states=states.data;out.row_states_bytes=rows;out.row_families=families.data;out.row_families_bytes=rows;
    cugeo_geometry_cuda_stats stats=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    const auto result=cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,&stats,&d);

    std::vector<uint8_t> h_status(rows),h_states(rows),h_families(rows);std::vector<int32_t> h_srid(rows);
    if (rows) {
        cuda(cudaMemcpy(h_status.data(),status.data,rows,cudaMemcpyDeviceToHost));
        cuda(cudaMemcpy(h_states.data(),states.data,rows,cudaMemcpyDeviceToHost));
        cuda(cudaMemcpy(h_families.data(),families.data,rows,cudaMemcpyDeviceToHost));
        cuda(cudaMemcpy(h_srid.data(),srids.data,rows*4,cudaMemcpyDeviceToHost));
    }
    // Under the flag a malformed row (a failure that alone is
    // CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) is `rejected`, reads as NULL and fails nothing;
    // every other failure is `failed`.
    uint64_t failed=0,first_row=0,rejected=0,first_rejected_row=0;uint8_t first=0,first_rejected=0;
    uint32_t family_mask=0,axes_mask=0;bool nonempty_multipolygon=false;
    int32_t lo=INT32_MAX,hi=INT32_MIN;uint64_t first_point=UINT64_MAX,first_region=UINT64_MAX;
    for (uint64_t i=0;i<rows;++i) {
        const Expected e=oracle(column.records[i],column.valid[i],column.srid,
                                column.flags&CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID,column.flags&CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID,
                                column.flags&CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID);
        const std::string where=name+" row "+std::to_string(i);
        if (h_status[i]!=e.status) {
            std::cerr<<where<<" record hex: ";
            for (auto byte:column.records[i]) std::cerr<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(byte);
            std::cerr<<std::dec<<'\n';
        }
        expect(h_status[i]==e.status,where+": status "+std::to_string(h_status[i])+" expected "+std::to_string(e.status));
        const bool malformed=admit_mode && e.status>=CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE &&
                             expected_status(e.status)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
        if (malformed) {
            if (!rejected++) { first_rejected_row=i;first_rejected=e.status; }
            expect(h_states[i]==CUGEO_GEOMETRY_CUDA_NULL && h_families[i]==0,where+": admitted row reads as NULL");
        } else if (e.status>=CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE) {
            if (!failed++) { first_row=i;first=e.status; }
        } else {
            expect(h_states[i]==e.state,where+": state "+std::to_string(h_states[i])+" expected "+std::to_string(e.state));
            expect(h_families[i]==e.family,where+": family");
            if (e.state==CUGEO_GEOMETRY_CUDA_EMPTY) ++tally.empty; else if (e.state==CUGEO_GEOMETRY_CUDA_NONEMPTY) ++tally.nonempty;
            if (e.family==7) ++tally.collections;
        }
        if (e.status==CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL || malformed) axes_mask|=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        expect(h_srid[i]==(!malformed && (e.admitted || e.status==CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH) ? e.srid : 0),
               where+": srid");
        if (e.admitted && !malformed) {
            const auto t=Parser::type(Parser{column.records[i].data(),column.records[i].size()}.word(1,column.records[i][0]));
            nonempty_multipolygon|=e.family==6 && e.nonempty;
            family_mask|=1u<<(e.family-1);axes_mask|=1u<<t.dim;lo=std::min(lo,e.srid);hi=std::max(hi,e.srid);
            if (e.family==1) first_point=std::min(first_point,i); else first_region=std::min(first_region,i);
        }
    }
    const cugeo_geometry_cuda_status want=failed ? expected_status(first) : CUGEO_GEOMETRY_CUDA_SUCCESS;
    expect(result==want,name+": status "+std::to_string(result)+" expected "+std::to_string(want)+" ("+d.message+")");
    expect(d.status==want,name+": diagnostic status");
    // A call that fails reports its failures; one that admits rows reports them.
    const uint64_t reported=failed ? failed : rejected,reported_row=failed ? first_row : first_rejected_row;
    const uint8_t reported_status=failed ? first : first_rejected;
    expect(report.row_statuses_final==1 && report.failed_rows==reported &&
               (!reported || (report.first_failure_row==reported_row && report.first_failure_status==reported_status)),
           name+": failure report");
    expect(report.family_mask==family_mask && report.axes_mask==axes_mask && report.srid_min==lo &&
               report.srid_max==hi && report.first_point_row==first_point && report.first_region_row==first_region,
           name+": column facts");
    expect(report.nonempty_multipolygon==uint32_t(nonempty_multipolygon),name+": MultiPolygon occupancy");
    if (reported) {
        const std::string prefix="invalid WKB row "+std::to_string(reported_row)+":";
        expect(std::string(d.message).rfind(prefix,0)==0,name+": diagnostic "+d.message);
    }
    ++tally.cases;tally.rows+=rows;tally.failed+=failed;tally.admitted+=rejected;
    return stats;
}
void each_encoding(cugeo_geometry_cuda_context* context,const std::string& name,const Column& column,cudaStream_t stream) {
    run(context,name,column,stream,0,false);run(context,name+" int64",column,stream,5,true);
}

// A random geometry: nested GeometryCollections, every family, empties.
Record random_geometry(std::mt19937_64& random,const Enc& e,unsigned depth) {
    const unsigned pick=unsigned(random()%(depth<3 ? 8 : 7));
    auto coin=[&] { return (random()&1)!=0; };
    switch (pick) {
    case 0: return coin() ? point(e,nan_,nan_) : point(e,double(random()%100),-1.5);
    case 1: return line(e,random()%3==0 ? 0 : 2+uint32_t(random()%6));
    case 2: { std::vector<uint32_t> rings;for (unsigned r=random()%3;r;--r) rings.push_back(4+uint32_t(random()%5));
              return polygon(e,rings); }
    case 3: { std::vector<Record> m;for (unsigned i=random()%4;i;--i) m.push_back(point(member(e,coin()),coin() ? nan_ : 1.0,coin() ? nan_ : 2.0));
              return multi(4,e,m); }
    case 4: { std::vector<Record> m;for (unsigned i=random()%3;i;--i) m.push_back(line(member(e,coin()),coin() ? 0 : 3));
              return multi(5,e,m); }
    case 5: { std::vector<Record> m;for (unsigned i=random()%3;i;--i) m.push_back(polygon(member(e,coin()),coin() ? std::vector<uint32_t>{} : std::vector<uint32_t>{5}));
              return multi(6,e,m); }
    default: { std::vector<Record> m;for (unsigned i=random()%4;i;--i) m.push_back(random_geometry(random,member(e,coin()),depth+1));
               return multi(7,e,m); }
    }
}
Enc random_enc(std::mt19937_64& random) {
    Enc e;e.little=random()&1;e.dim=uint32_t(random()%4);e.ewkb=random()%3==0;if (random()%5==0) e.srid=0;return e;
}
}

int main(int argc,char** argv) {
    bool small=false;
    for (int i=1;i<argc;++i) {
        if (!std::strcmp(argv[i],"--small")) small=true;
        else if (!std::strcmp(argv[i],"--admit")) admit_mode=true;
        else { std::cerr<<"unknown argument "<<argv[i]<<'\n';return 2; }
    }
    try {
        cuda(cudaSetDevice(0));
        cugeo_geometry_cuda_context_options options=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;options.owned_device_bytes=512ull<<20;
        options.host_output_bytes=16ull<<20;options.output_rows=1024;
        options.point_tile=128;options.work_per_launch=1024;
        cugeo_geometry_cuda_context* context=nullptr;cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        if (cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&d)) throw std::runtime_error(d.message);
        cudaStream_t stream=nullptr;cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        std::mt19937_64 random(0x15e3f7u);

        // 1. EMPTY and nonempty of every family, dimension, byte order and encoding.
        for (uint32_t dim=0;dim<4;++dim) for (bool little:{true,false}) for (bool ewkb:{false,true}) {
            Enc e;e.little=little;e.dim=dim;e.ewkb=ewkb;const Enc o=member(e,!little);
            Column c;c.records={
                point(e,nan_,nan_),point(e,1,2),point(e,nan_,1),point(e,1,inf_),point_zm(e,nan_,nan_,5,6),
                point_zm(e,nan_,2,nan_,nan_),multi(4,e,{point_zm(o,nan_,nan_,1,nan_)}),line(e,0),line(e,2),
                polygon(e,{}),polygon(e,{5,4}),multi(4,e,{}),multi(4,e,{point(o,nan_,nan_),point(e,nan_,nan_)}),
                multi(4,e,{point(o,nan_,nan_),point(e,3,4)}),multi(5,e,{line(o,0)}),multi(5,e,{line(o,0),line(e,3)}),
                multi(6,e,{polygon(o,{}),polygon(e,{})}),multi(6,e,{polygon(o,{4})}),multi(7,e,{}),
                multi(7,e,{point(o,nan_,nan_)}),multi(7,e,{multi(7,o,{line(e,0)}),multi(6,e,{})}),
                multi(7,e,{multi(7,o,{multi(7,e,{point(o,5,6)})})}),{}};
            c.valid.assign(c.records.size(),true);c.valid.back()=false;
            {
                Enc s=e;s.srid=0;c.records.push_back(multi(7,s,{multi(4,member(s,little),{point(o,nan_,nan_)})}));
                c.valid.push_back(true);
            }
            each_encoding(context,"families dim "+std::to_string(dim)+(little ? " le" : " be")+(ewkb ? " ewkb" : ""),c,stream);
        }
        // 2. Every failure alone, then each among valid rows (precedence).
        {
            const Enc le,be{false},z{true,CUGEO_GEOMETRY_CUDA_XYZ};
            Record trailing=point(le,1,2);trailing.push_back(0);
            Record count_overflow=head(2,le);u32(count_overflow,0x80000000u,true);
            Record gc_overflow=head(7,le);u32(gc_overflow,0xffffffffu,true);
            Record lying_gc=head(7,le);u32(lying_gc,1000,true);{auto p=point(le,1,1);lying_gc.insert(lying_gc.end(),p.begin(),p.end());}
            Record bad_member=multi(7,le,{point(le,1,1)});bad_member[9]=9;
            Record lying_then_bad=head(7,le);u32(lying_then_bad,50,true);
            {auto p=point(le,1,1);p[0]=4;lying_then_bad.insert(lying_then_bad.end(),p.begin(),p.end());}
            Record curve=head(8,le);u32(curve,0,true);
            Record iso_flags=head(2,le);iso_flags[4]=0x80;iso_flags[2]=0x03;iso_flags[3]=0x00; // 1002|Z flag
            Enc srid4326=le;srid4326.srid=4326;
            Enc member_srid=le;member_srid.srid=0;
            const std::vector<Record> failures={
                Record{1,1,0},point(le,1,2),Record{7,1,0,0,0},curve,iso_flags,
                multi(4,le,{line(le,2)}),multi(7,le,{point(member_srid,1,1)}),multi(7,le,{point(z,1,1)}),
                multi(6,le,{polygon(z,{4})}),trailing,line(le,1),polygon(le,{3}),polygon(le,{5},false),
                multi(7,le,{polygon(be,{4},false)}),point(srid4326,1,2),count_overflow,gc_overflow,lying_gc,
                bad_member,lying_then_bad,multi(6,le,{polygon(le,{4},false),line(le,1)})};
            for (size_t i=0;i<failures.size();++i) {
                Column alone;alone.records={failures[i]};alone.valid={true};
                if (i==1) alone.records[0].resize(12);  // truncated Point
                each_encoding(context,"failure "+std::to_string(i),alone,stream);
                Column among;among.records={point(le,1,1),alone.records[0],multi(7,be,{}),alone.records[0],{}};
                among.valid={true,true,true,true,false};
                each_encoding(context,"failure among "+std::to_string(i),among,stream);
            }
            Column every;for (auto& r:failures) { every.records.push_back(r);every.valid.push_back(true); }
            each_encoding(context,"every failure",every,stream);
            // nvcc 13.2.86 count_overflow regression: a big-endian LineString
            // child with count 0xff000003 in a MultiLineString must report
            // COUNT_OVERFLOW, not TRUNCATED. This is independent of the
            // nvcc 13.1 wkb_type EWKB Z-flag miscompile (src/io/wkb_record.cuh).
            for (bool little:{false,true}) for (uint32_t n:{0x7fffffffu,0x80000000u,0xff000003u,0xffffffffu}) {
                const Enc e{little};
                auto child=head(2,e);u32(child,n,little);
                Column c;
                c.records={child,multi(5,le,{child}),point(le,1,1),multi(7,be,{child})};
                c.valid={true,true,true,true};
                each_encoding(context,"count boundary "+std::to_string(n)+"/"+std::to_string(little),c,stream);
            }
            Column srid;srid.srid=4326;srid.records={point(srid4326,1,1),point(le,2,2),multi(7,srid4326,{})};
            srid.valid={true,true,true};each_encoding(context,"column SRID",srid,stream);
            Column none;each_encoding(context,"empty column",none,stream);
            Column nulls;nulls.records={{},{},{}};nulls.valid={false,false,false};each_encoding(context,"all NULL",nulls,stream);
        }
        // 3. Divergent warps: rows whose walks end at very different depths
        // side by side, and a partial last warp.
        {
            const Enc le,be{false};
            Column c;
            for (unsigned i=0;i<203;++i) {
                switch ((i*37u+i/32u)%7u) {
                case 0: c.records.push_back({});c.valid.push_back(false);continue;
                case 1: c.records.push_back(Record{1,1});break;
                case 2: { std::vector<Record> m;for (unsigned k=0;k<1+i%9;++k) m.push_back(polygon(member(be,k&1),{4+k,5,4}));
                          c.records.push_back(multi(7,le,{multi(6,be,m),multi(7,le,{point(be,nan_,nan_)})}));break; }
                case 3: c.records.push_back(point(i&1 ? le : be,nan_,nan_));break;
                case 4: c.records.push_back(multi(7,be,{multi(7,le,{multi(7,be,{})})}));break;
                case 5: c.records.push_back(line(le,2+i%40));break;
                default: c.records.push_back(polygon(be,{4}));break;
                }
                c.valid.push_back(true);
            }
            each_encoding(context,"divergent warps",c,stream);
            Column clean=c;for (auto& r:clean.records) if (r.size()==2) r=multi(5,le,{});
            each_encoding(context,"divergent warps valid",clean,stream);
        }
        // 4. Random nested columns, clean and corrupted.
        {
            const unsigned rows=small ? 2000 : 20000;
            Column c;
            for (unsigned i=0;i<rows;++i) { c.records.push_back(random_geometry(random,random_enc(random),0));c.valid.push_back(random()%9!=0); }
            for (auto& r:c.records) if (r.size()>9 && (r[1]&0x20) == 0 && (r[4]&0x20)==0) {}
            each_encoding(context,"random",c,stream);
            Column corrupted=c;
            for (auto& r:corrupted.records) if (!r.empty() && random()%4==0) {
                const uint8_t values[]={0,1,2,3,4,5,6,7,8,0x20,0x80,0xff};
                r[random()%r.size()]=values[random()%12];
                if (random()%7==0) r.pop_back();
                if (random()%11==0) r.push_back(0);
            }
            each_encoding(context,"random corrupted",corrupted,stream);
        }
        // 4b. Hostile records: deep nesting, saturating and lying counts,
        // byte-order flips at every level, flag combinations and NaN
        // spellings, each beside short rows in one warp.
        {
            const Enc le,be{false},zm{true,CUGEO_GEOMETRY_CUDA_XYZM},bez{false,CUGEO_GEOMETRY_CUDA_XYZ};
            auto nest=[&](unsigned depth,Record leaf,bool flip) {
                for (unsigned k=0;k<depth;++k) leaf=multi(7,flip && (k&1) ? be : le,{leaf});
                return leaf;
            };
            Record deep=nest(4000,point(le,1,2),true),deep_empty=nest(4000,point(be,nan_,nan_),true);
            Record deep_cut=deep;deep_cut.resize(deep.size()-3);
            // GeometryCollections each claiming 2^31-1 members, nested 64
            // deep: the pending count grows past 2^37 and the row ends
            // truncated.
            Record lying=head(7,le);
            for (unsigned k=0;k<64;++k) { u32(lying,0x7fffffffu,true);Record h=head(7,le);lying.insert(lying.end(),h.begin(),h.end()); }
            u32(lying,0,true);
            Record rings=multi(7,be,{});rings.resize(5);u32(rings,1,false);
            {Record p=head(6,le);u32(p,1,true);Record q=head(3,le);u32(q,0x7fffffffu,true);
             p.insert(p.end(),q.begin(),q.end());rings.insert(rings.end(),p.begin(),p.end());}
            Record flips=multi(7,be,{multi(6,member(be,true),{polygon(member(be,false),{4}),polygon(member(be,true),{})}),
                                     multi(4,member(be,false),{point(member(be,true),nan_,nan_)})});
            Record iso_srid=head(1,le);iso_srid[1]=0xe9;iso_srid[2]=0x03;iso_srid[4]=0x20;u32(iso_srid,0,true);
            f64(iso_srid,1,true);f64(iso_srid,2,true);f64(iso_srid,3,true);  // ISO 1001 + SRID flag
            Record iso_m_zflag=head(1,le);iso_m_zflag[1]=0xd1;iso_m_zflag[2]=0x07;iso_m_zflag[4]=0x80;  // 2001 | Z
            f64(iso_m_zflag,1,true);f64(iso_m_zflag,2,true);f64(iso_m_zflag,3,true);f64(iso_m_zflag,4,true);
            const double neg_nan=-nan_,snan=std::numeric_limits<double>::signaling_NaN();
            Record nan_spellings=multi(4,zm,{point_zm(zm,neg_nan,snan,1,2),point_zm(zm,snan,neg_nan,nan_,nan_)});
            Record half_nan=multi(4,bez,{point_zm(bez,nan_,nan_,1,0),point_zm(member(bez,true),-0.0,nan_,0,0)});
            Record negzero_ring=polygon(le,{});negzero_ring.resize(5);u32(negzero_ring,1,true);u32(negzero_ring,4,true);
            for (double x:{-0.0,1.0,1.0,0.0}) { f64(negzero_ring,x,true);f64(negzero_ring,x==1.0 ? 1.0 : 0.0,true); }
            const std::vector<Record> hostile={deep,deep_empty,deep_cut,lying,rings,flips,iso_srid,iso_m_zflag,
                                                nan_spellings,half_nan,negzero_ring,Record{1},Record{0,0,0,0,7,0,0,0}};
            for (size_t i=0;i<hostile.size();++i) {
                Column c;
                for (unsigned k=0;k<40;++k) {
                    c.records.push_back(k%13==i%13 ? hostile[i] : k&1 ? point(le,k,k) : multi(7,be,{}));
                    c.valid.push_back(k%17!=5);
                }
                each_encoding(context,"hostile "+std::to_string(i),c,stream);
                Column alone;alone.records={hostile[i]};alone.valid={true};
                each_encoding(context,"hostile alone "+std::to_string(i),alone,stream);
            }
        }
        for(int32_t requested:{0,3857}) for(bool postgis:{false,true}) for(bool project:{false,true}) {
            Enc encoded;encoded.srid=4326;const Enc plain;
            Column c;c.srid=requested;c.flags=CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|
                (postgis ? CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID : 0)|(project ? CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY : 0);
            for(uint32_t dim=CUGEO_GEOMETRY_CUDA_XY;dim<=CUGEO_GEOMETRY_CUDA_XYZM;++dim) for(bool little:{false,true}) {
                encoded.dim=dim;encoded.little=little;const auto m=member(encoded,!little);
                const std::vector<Record> rows={point(encoded,1,2),point(encoded,nan_,nan_),line(encoded,0),
                    line(encoded,2),polygon(encoded,{}),polygon(encoded,{4}),multi(4,encoded,{point(m,1,2)}),
                    multi(5,encoded,{line(m,0)}),multi(6,encoded,{polygon(m,{4})}),multi(7,encoded,{point(m,1,2)})};
                for(const auto& row:rows) { c.records.push_back(row);c.valid.push_back(true); }
            }
            c.records.push_back(point(plain,3,4));c.valid.push_back(true);
            c.records.push_back({});c.valid.push_back(false);
            each_encoding(context,"explicit SRID families",c,stream);
            for(const Record& record:{Record{1,1,0,0,32,1},multi(4,encoded,{point(encoded,1,2)}),
                                     polygon(encoded,{4},false)}) {
                Column invalid;invalid.srid=requested;invalid.flags=c.flags;
                invalid.records={record};invalid.valid={true};
                each_encoding(context,"explicit SRID typed failure",invalid,stream);
            }
            Column nulls;nulls.srid=requested;nulls.flags=c.flags;nulls.records={{},{}};nulls.valid={false,false};
            each_encoding(context,"explicit all NULL bounds",nulls,stream);
        }
        // RECORD_SRID: a record's SRID is its root EWKB SRID clamped as
        // PostGIS clamps it, or 0 without one, and records of different
        // SRIDs are admitted. 4294967291 is the SRID word of -5.
        for(int32_t requested:{0,3857}) for(bool postgis:{false,true}) {
            Column c;c.srid=requested;c.flags=CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID|(postgis ? CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID : 0);
            for(int64_t srid:{int64_t(-1),int64_t(0),int64_t(4326),int64_t(3857),int64_t(4294967291),
                              int64_t(1000000),int64_t(2147483647)})
                for(bool little:{false,true}) {
                    Enc e;e.little=little;e.srid=srid;
                    for(const Record& row:{point(e,1,2),point(e,nan_,nan_),polygon(e,{}),polygon(e,{4}),
                                           multi(7,e,{point(member(e,!little),1,2)})}) {
                        c.records.push_back(row);c.valid.push_back(true);
                    }
                }
            c.records.push_back({});c.valid.push_back(false);
            each_encoding(context,"record SRID mixed",c,stream);
            Enc e;e.srid=4326;
            Column invalid;invalid.srid=requested;invalid.flags=c.flags;
            invalid.records={point(e,1,2),multi(4,e,{point(e,1,2)})};invalid.valid={true,true};
            each_encoding(context,"record SRID typed failure",invalid,stream);
        }
        // 5. Descriptor refusals.
        {
            cugeo_geometry_cuda_cuda_wkb_column_desc in=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
            cugeo_geometry_cuda_cuda_wkb_states_desc out=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_states_desc);
            in.kind=CUGEO_GEOMETRY_CUDA_REGION;
            expect(cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"kind refusal");
            in.kind=CUGEO_GEOMETRY_CUDA_ANY;in.flags=CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX;
            expect(cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"hex refusal");
            in.flags=1u<<31;
            expect(cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown column flag");
            in.flags=CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID;
            expect(cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                       std::strstr(d.message,"exclude each other"),"explicit and record SRID refusal");
            in.flags=CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID;in.identity.srid_mode=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
            expect(cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                   "record SRID requires uniform identity mode");
            in.identity.srid_mode=CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
            in.flags=0;out.flags=1;
            expect(cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"flags refusal");
        }
        {
            const Enc le;
            Column c;c.records={point(le,1,2),point(le,nan_,nan_),Record{}};c.valid={true,true,false};
            std::vector<uint8_t> payload;std::vector<int32_t> offsets{0};
            for (auto& r:c.records) { payload.insert(payload.end(),r.begin(),r.end());offsets.push_back(int32_t(payload.size())); }
            const uint64_t rows=c.records.size();const uint8_t bitmap=0x3;
            // Inputs sit 256 bytes apart in one allocation, so an output
            // adjacent to one input never reaches another.
            struct Input { const char* name; size_t at; uint64_t bytes; };
            const Input inputs[]={{"payload",256,payload.size()},{"offsets",512,offsets.size()*4},{"validity",768,1}};
            Device<uint8_t> arena(1024);
            cuda(cudaMemcpyAsync(arena.data+inputs[0].at,payload.data(),inputs[0].bytes,cudaMemcpyHostToDevice,stream));
            cuda(cudaMemcpyAsync(arena.data+inputs[1].at,offsets.data(),inputs[1].bytes,cudaMemcpyHostToDevice,stream));
            cuda(cudaMemcpyAsync(arena.data+inputs[2].at,&bitmap,1,cudaMemcpyHostToDevice,stream));
            cuda(cudaStreamSynchronize(stream));
            const char* names[]={"row_states","row_families","row_status","row_srid"};
            for (unsigned output=0;output<4;++output) for (const auto& input:inputs) {
                const uint64_t width=output==3 ? 4 : 1,bytes=rows*width,end=input.at+input.bytes;
                const struct { uint64_t start; bool overlaps; } placements[]={
                    {(end-1)/width*width,true},{input.at+width-bytes,true},
                    {(end+width-1)/width*width,false},{input.at-bytes,false}};
                for (const auto& p:placements) {
                    const std::string name=std::string("overlap ")+names[output]+" "+input.name+" at "+
                        std::to_string(p.start);
                    Device<uint8_t> states(rows),families(rows),status(rows);Device<int32_t> srids(rows);
                    uint8_t* own[]={states.data,families.data,status.data,reinterpret_cast<uint8_t*>(srids.data)};
                    own[output]=arena.data+p.start;
                    cugeo_geometry_cuda_cuda_wkb_column_desc in=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
                    in.kind=CUGEO_GEOMETRY_CUDA_ANY;in.rows=rows;
                    in.payload=arena.data+inputs[0].at;in.payload_bytes=inputs[0].bytes;
                    in.offsets=reinterpret_cast<const int32_t*>(arena.data+inputs[1].at);in.offsets_bytes=inputs[1].bytes;
                    in.validity=arena.data+inputs[2].at;in.validity_bytes=inputs[2].bytes;
                    in.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
                    in.identity.hi=in.identity.assurance_hi=7;in.identity.lo=in.identity.assurance_lo=8;
                    in.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;in.identity.srid=c.srid;
                    expect(!cugeo_geometry_cuda_context_cuda_identity(context,&in.cuda_context,&in.device_ordinal,&d),"identity");
                    in.producer_stream=stream;
                    in.row_status=own[2];in.row_status_bytes=rows;
                    in.row_srid=reinterpret_cast<int32_t*>(own[3]);in.row_srid_bytes=rows*4;
                    cugeo_geometry_cuda_cuda_wkb_states_desc out=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_states_desc);
                    out.row_states=own[0];out.row_states_bytes=rows;out.row_families=own[1];out.row_families_bytes=rows;
                    const auto result=cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d);
                    if (p.overlaps) {
                        expect(result==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,name+": status "+std::to_string(result)+" ("+d.message+")");
                        continue;
                    }
                    expect(result==CUGEO_GEOMETRY_CUDA_SUCCESS,name+": status "+std::to_string(result)+" ("+d.message+")");
                    std::vector<uint8_t> h_states(rows),h_families(rows),h_status(rows);
                    cuda(cudaMemcpy(h_states.data(),own[0],rows,cudaMemcpyDeviceToHost));
                    cuda(cudaMemcpy(h_families.data(),own[1],rows,cudaMemcpyDeviceToHost));
                    cuda(cudaMemcpy(h_status.data(),own[2],rows,cudaMemcpyDeviceToHost));
                    for (uint64_t i=0;i<rows;++i) {
                        const Expected e=oracle(c.records[i],c.valid[i],c.srid);
                        expect(h_status[i]==e.status && h_states[i]==e.state && h_families[i]==e.family,
                               name+": row "+std::to_string(i));
                    }
                }
            }
        }
        // Empty spans overlap nothing, even when their pointers lie inside live buffers.
        {
            Device<uint8_t> arena(1024);
            cuda(cudaMemsetAsync(arena.data,0,1024,stream));
            cuda(cudaStreamSynchronize(stream));
            const char* names[]={"row_states","row_families","row_status","row_srid"};
            const Expected null_row=oracle(Record{},false,0);
            const auto run=[&](const std::string& name,uint64_t rows,const uint8_t* payload,uint64_t payload_bytes,
                               uint64_t offsets_bytes,uint64_t validity_bytes,unsigned output,uint8_t* span) {
                Device<uint8_t> states(rows),families(rows),status(rows);Device<int32_t> srids(rows);
                uint8_t* own[]={states.data,families.data,status.data,reinterpret_cast<uint8_t*>(srids.data)};
                own[output]=span;
                cugeo_geometry_cuda_cuda_wkb_column_desc in=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
                in.kind=CUGEO_GEOMETRY_CUDA_ANY;in.rows=rows;
                in.payload=payload;in.payload_bytes=payload_bytes;
                in.offsets=reinterpret_cast<const int32_t*>(arena.data+512);in.offsets_bytes=offsets_bytes;
                in.validity=arena.data+768;in.validity_bytes=validity_bytes;
                in.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
                in.identity.hi=in.identity.assurance_hi=7;in.identity.lo=in.identity.assurance_lo=8;
                in.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;in.identity.srid=0;
                expect(!cugeo_geometry_cuda_context_cuda_identity(context,&in.cuda_context,&in.device_ordinal,&d),"identity");
                in.producer_stream=stream;
                in.row_status=own[2];in.row_status_bytes=rows;
                in.row_srid=reinterpret_cast<int32_t*>(own[3]);in.row_srid_bytes=rows*4;
                cugeo_geometry_cuda_cuda_wkb_states_desc out=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_states_desc);
                out.row_states=own[0];out.row_states_bytes=rows;out.row_families=own[1];out.row_families_bytes=rows;
                const auto result=cugeo_geometry_cuda_geometry_wkb_states_device(context,&in,&out,nullptr,&d);
                expect(result==CUGEO_GEOMETRY_CUDA_SUCCESS,name+": status "+std::to_string(result)+" ("+d.message+")");
                std::vector<uint8_t> h_states(rows),h_families(rows),h_status(rows);
                if (rows) {
                    cuda(cudaMemcpy(h_states.data(),own[0],rows,cudaMemcpyDeviceToHost));
                    cuda(cudaMemcpy(h_families.data(),own[1],rows,cudaMemcpyDeviceToHost));
                    cuda(cudaMemcpy(h_status.data(),own[2],rows,cudaMemcpyDeviceToHost));
                }
                for (uint64_t i=0;i<rows;++i)
                    expect(h_status[i]==null_row.status && h_states[i]==null_row.state && h_families[i]==null_row.family,
                           name+": row "+std::to_string(i));
            };
            for (unsigned output=0;output<4;++output) {
                const uint64_t rows=3;
                run(std::string("empty payload inside ")+names[output],rows,arena.data+1,0,(rows+1)*4,1,output,arena.data);
            }
            struct Input { const char* name; size_t at; uint64_t bytes; };
            const Input inputs[]={{"payload",256,16},{"offsets",512,4},{"validity",768,8}};
            for (unsigned output=0;output<4;++output) for (const auto& input:inputs) {
                const uint64_t width=output==3 ? 4 : 1;
                for (const uint64_t at:{input.at,input.at+width}) {
                    if (at>=input.at+input.bytes) continue;
                    run(std::string("empty ")+names[output]+" inside "+input.name+" at "+std::to_string(at),0,
                        arena.data+256,16,4,8,output,arena.data+at);
                }
            }
        }
        // 7. Under the flag a column without a rejected row is scanned once,
        // with the work of the scan without the flag; a column with one is
        // scanned again.
        if (admit_mode) {
            const Enc le;
            Column clean;clean.records={point(le,1,2),multi(7,le,{}),{}};clean.valid={true,true,false};
            Column malformed=clean;malformed.records[0].resize(12);
            const auto flagged=run(context,"clean column under the flag",clean,stream);
            const auto admitted=run(context,"admitted column",malformed,stream);
            admit_mode=false;
            const auto plain=run(context,"clean column without the flag",clean,stream);
            admit_mode=true;
            expect(flagged.kernel_launches==plain.kernel_launches && flagged.primitive_calls==plain.primitive_calls &&
                       flagged.d2h_bytes==plain.d2h_bytes && flagged.scalar_reads==plain.scalar_reads &&
                       flagged.scratch_bytes==plain.scratch_bytes,
                   "clean column under the flag: same work");
            expect(admitted.kernel_launches>plain.kernel_launches && admitted.primitive_calls==2*plain.primitive_calls &&
                       admitted.d2h_bytes==2*plain.d2h_bytes && admitted.scalar_reads==2*plain.scalar_reads,
                   "admitted column: scanned twice");
            expect(tally.admitted>0 && tally.failed>0,"under the flag, rows were both admitted and failed");
        }
        cuda(cudaStreamDestroy(stream));cugeo_geometry_cuda_context_release(context);
        std::cout<<"WKB row states"<<(admit_mode ? " under CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED: " : ": ")<<tally.cases
                 <<" cases, "<<tally.rows<<" rows ("<<tally.empty<<" EMPTY, "
                 <<tally.nonempty<<" nonempty, "<<tally.collections<<" GeometryCollection, "<<tally.failed
                 <<" failed, "<<tally.admitted<<" admitted) match the recursive host oracle\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
    return 0;
}
