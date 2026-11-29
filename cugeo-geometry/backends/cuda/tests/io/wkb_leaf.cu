// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/io/wkb_transform.cuh"
#include "../sdk/wkb_result_fixture.hpp"
#include "cugeo/geometry/cuda/device/ring_classification.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {
namespace wire=wkb_result_fixture;
using cugeo_geometry_cuda::wkb::Leaf;
using cugeo_geometry_cuda::wkb::LeafCursor;
using cugeo_geometry_cuda::wkb::LeafStep;
using Bytes=std::vector<uint8_t>;
struct FixtureRow { const char *name,*hex; unsigned family,occupied; };
#include "wkb_leaf_records.hpp"

size_t assertions=0,protections=0;
void expect(bool ok,const std::string& why) { ++assertions;wire::require(ok,why); }
void checked(cudaError_t status) { wire::require(status==cudaSuccess,cudaGetErrorString(status)); }
uint64_t bits(double value) { uint64_t out;std::memcpy(&out,&value,8);return out; }
double real(uint64_t value) { double out;std::memcpy(&out,&value,8);return out; }
__host__ __device__ uint64_t mix(uint64_t h,uint64_t value) { return (h^value)*0x100000001b3ull; }
constexpr uint64_t seed=0xcbf29ce484222325ull;
struct Observation { Leaf leaf;uint64_t digest=seed,edges=0;unsigned origin=0; };
struct Result { unsigned count=0,status=0;bool stable=false,reusable=false;Observation leaves[32]; };
struct Case {
    std::string name;
    Bytes bytes;
    std::vector<Observation> leaves;
    std::vector<uint64_t> claims;
    uint8_t family=0,dimension=CUGEO_GEOMETRY_CUDA_XY,state=CUGEO_GEOMETRY_CUDA_NULL;
    uint32_t error=0;
    bool invalid_offsets=false;
    uint64_t alias_row=UINT64_MAX,alias_offset=0;
};

unsigned locate_origin(const wire::Line& ring) {
    bool odd=false;
    for (size_t i=1;i<ring.size();++i) {
        const double ax=real(ring[i-1][0]),ay=real(ring[i-1][1]);
        const double bx=real(ring[i][0]),by=real(ring[i][1]);
        if (ax*by==ay*bx && (ax!=bx || ay!=by) &&
            std::min(ax,bx)<=0 && std::max(ax,bx)>=0 && std::min(ay,by)<=0 && std::max(ay,by)>=0) return 1;
        if ((ay>0)!=(by>0)) odd^=ax+(bx-ax)*(-ay)/(by-ay)>0;
    }
    return odd ? 2 : 0;
}
Observation logical_leaf(const wire::Tree& t,bool claimed=false) {
    Observation out{};
    bool occupied=!t.rings.empty() && !t.rings.front().empty();
    if (t.family==1) occupied=claimed || !(std::isnan(real(t.rings[0][0][0])) && std::isnan(real(t.rings[0][0][1])));
    out.leaf.family=t.family;out.leaf.dimension=t.axes;out.leaf.occupied=occupied;
    for (const auto& ring:t.rings) {
        out.digest=mix(out.digest,ring.size());
        for (const auto& point:ring) for (auto word:point) out.digest=mix(out.digest,word);
        if (t.family!=1 && !ring.empty()) out.edges+=ring.size()-1;
    }
    if (t.family==3 && occupied) {
        out.origin=locate_origin(t.rings[0]);
        for (size_t i=1;i<t.rings.size();++i) {
            const auto hole=locate_origin(t.rings[i]);
            if (hole==1) out.origin=1;
            else if (hole==2) out.origin=0;
        }
    }
    return out;
}
Bytes unhex(const char* hex) {
    Bytes out;
    for (size_t i=0;hex[i];i+=2) out.push_back(uint8_t(std::stoul(std::string(hex+i,2),nullptr,16)));
    return out;
}
Case captured(const FixtureRow& row) {
    Case out;out.name=row.name;
    if (!row.hex) return out;
    out.bytes=unhex(row.hex);out.family=uint8_t(row.family);
    wire::Reader reader{out.bytes};const auto tree=reader.geometry();
    wire::visit(tree,[&](const auto&,const wire::Tree& t) {
        if (t.family>3) return;
        auto leaf=logical_leaf(t);leaf.leaf.first=t.header_offset;leaf.leaf.order=out.bytes[t.header_offset];
        const bool srid=out.bytes[t.header_offset+4]&0x20;
        leaf.leaf.body=t.header_offset+5+(srid ? 4 : 0);
        uint64_t size=5+(srid ? 4 : 0)+(t.family==3 ? 4 : 0);
        for (const auto& ring:t.rings) size+=(t.family==1 ? 0 : 4)+ring.size()*8*(2+(t.axes&1)+(t.axes>>1));
        leaf.leaf.last=leaf.leaf.first+size;out.leaves.push_back(leaf);
    });
    unsigned occupied=0;
    for (const auto& leaf:out.leaves) occupied+=leaf.leaf.occupied;
    expect(occupied==row.occupied,out.name+": captured occupied leaves");
    out.state=occupied ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
    return out;
}
void word(Bytes& out,uint64_t value,unsigned width,bool little) {
    for (unsigned i=0;i<width;++i) out.push_back(uint8_t(value>>(8*(little ? i : width-1-i))));
}
// Expected spans are recorded while authoring bytes from the logical tree,
// independently of the device walk and its counters.
void encode(Case& out,const wire::Tree& t,bool little,bool iso,bool srid,bool alternate,bool claim,unsigned depth=0) {
    const auto first=out.bytes.size();
    const bool order=little^((depth&1) && alternate);
    word(out.bytes,order,1,true);
    const uint32_t type=iso ? t.family+1000*t.axes : t.family|((t.axes&1) ? 0x80000000u : 0)|((t.axes&2) ? 0x40000000u : 0);
    word(out.bytes,type|(srid ? 0x20000000u : 0),4,order);
    if (srid) word(out.bytes,4326,4,order);
    if (t.family>3) {
        word(out.bytes,t.members.size(),4,order);
        for (const auto& child:t.members) encode(out,child,little,iso,srid,alternate,claim,depth+1);
        return;
    }
    if (t.family==3) word(out.bytes,t.rings.size(),4,order);
    for (const auto& ring:t.rings) {
        if (t.family!=1) word(out.bytes,ring.size(),4,order);
        for (const auto& point:ring) for (auto value:point) word(out.bytes,value,8,order);
    }
    const bool named=claim && t.family==1 && std::isnan(real(t.rings[0][0][0])) && std::isnan(real(t.rings[0][0][1]));
    auto leaf=logical_leaf(t,named);leaf.leaf.first=first;leaf.leaf.last=out.bytes.size();leaf.leaf.order=order;
    leaf.leaf.body=first+5+(srid ? 4 : 0);
    out.leaves.push_back(leaf);
    if (named) out.claims.push_back(first);
}
Case authored(std::string name,wire::Tree t,bool little=true,bool iso=false,bool srid=true,bool alternate=true,bool claim=false) {
    Case out;out.name=std::move(name);out.family=uint8_t(t.family);out.dimension=uint8_t(t.axes);
    encode(out,t,little,iso,srid,alternate,claim);
    out.state=CUGEO_GEOMETRY_CUDA_EMPTY;
    for (const auto& leaf:out.leaves) if (leaf.leaf.occupied) out.state=CUGEO_GEOMETRY_CUDA_NONEMPTY;
    return out;
}
wire::Point point(double x,double y,unsigned dim) {
    wire::Point out{bits(x),bits(y)};
    if (dim&1) out.push_back(bits(91));
    if (dim&2) out.push_back(bits(-37));
    return out;
}
wire::Tree shape(unsigned family,unsigned dim,bool empty=false) {
    wire::Tree t{family,dim,4326,{},{}};
    if (family==1) {
        const double n=std::numeric_limits<double>::quiet_NaN();
        t.rings={{point(empty ? n : 1,empty ? n : 2,dim)}};
    } else if (family==2) t.rings={empty ? wire::Line{} : wire::Line{point(-2,0,dim),point(2,0,dim),point(-2,0,dim)}};
    else if (family==3 && !empty) t.rings={
        {point(-4,-4,dim),point(4,-4,dim),point(4,4,dim),point(-4,4,dim),point(-4,-4,dim)},
        {point(-1,-1,dim),point(-1,1,dim),point(1,1,dim),point(1,-1,dim),point(-1,-1,dim)}};
    else if (family>=4 && family<=6 && !empty) t.members={shape(family-3,dim,true),shape(family-3,dim)};
    else if (family==7 && !empty) t.members={shape(1,dim,true),shape(5,dim),
        wire::Tree{7,dim,4326,{}, {shape(3,dim),shape(4,dim),shape(6,dim),shape(7,dim,true)}},shape(2,dim)};
    return t;
}

struct XY { double x,y; };
struct Vertices {
    cugeo_geometry_cuda::wkb::VertexSpan span;
    __device__ XY operator()(uint64_t i) const {
        double x=0,y=0;span.xy(i,x,y);return {x,y};
    }
};
__device__ Observation observe(cugeo_geometry_cuda_cpp_wkb_view view,Leaf leaf) {
    Observation out{};out.leaf=leaf;
    cugeo_geometry_cuda::wkb::SequenceCursor cursor;cursor.begin(view,leaf);
    cugeo_geometry_cuda::wkb::VertexSpan span{};cugeo_geometry_cuda::wkb::SequenceStep step;
    unsigned r=0;
    while ((step=cursor.next(span))==cugeo_geometry_cuda::wkb::SequenceStep::Sequence) {
        out.digest=mix(out.digest,span.count);
        for (uint64_t i=0;i<span.count;++i) for (unsigned axis=0;axis<ordinates(span.dimension);++axis) {
            uint64_t value=0;
            if (!span.bits(i,axis,value)) { out.leaf.family=0;return out; }
            out.digest=mix(out.digest,value);
        }
        uint64_t unchanged=91;
        double x=12,y=34;
        if (span.bits(span.count,0,unchanged) || span.bits(0,ordinates(span.dimension),unchanged) ||
            unchanged!=91 || span.xy(span.count,x,y) || x!=12 || y!=34) { out.leaf.family=0;return out; }
        if (leaf.family!=1 && span.count) out.edges+=span.count-1;
        if (leaf.family==3) {
            const auto location=unsigned(cugeo::geometry::cuda::device::classify_ring_binary64(span.count,Vertices{span},0,0));
            if (!r) out.origin=location;
            else if (location==1) out.origin=1;
            else if (location==2) out.origin=0;
        }
        ++r;
    }
    if (step==cugeo_geometry_cuda::wkb::SequenceStep::Error || cursor.next(span)!=step) out.leaf.family=0;
    return out;
}
struct Request { uint64_t row;bool demanded=true;unsigned mode=0; };
// A topology reader consumes exactly the spans published by the cursor;
// source maps may repeat rows and reorder them independently of storage.
__global__ void read_rows(cugeo_geometry_cuda_cpp_wkb_view view,const Request* requests,unsigned count,Result* result) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const auto request=requests[i];
    if (request.mode==1) view={};
    if (request.mode==2) view.failure=view.payload_size; // nonzero device count is a closed failure gate
    if (request.mode==3) view.payload_bytes=0;
    if (request.mode==4) view.nan_points_bytes=0;
    LeafCursor cursor;
    cursor.begin(view,request.row,request.demanded);
    Result out{};Leaf leaf{};LeafStep step;
    while ((step=cursor.next(leaf))==LeafStep::Leaf) {
        if (out.count==32) { out.status=UINT32_MAX;break; }
        out.leaves[out.count++]=observe(view,leaf);
    }
    if (out.status!=UINT32_MAX) out.status=cursor.status();
    out.stable=cursor.next(leaf)==step && cursor.status()==out.status &&
        (step==LeafStep::Error)==(out.status!=0);
    cursor.begin({},0);
    const bool failed=cursor.next(leaf)==LeafStep::Error;
    cursor.begin(view,request.row,request.demanded);
    const auto restarted=cursor.next(leaf);
    out.reusable=failed && (out.count ? restarted==LeafStep::Leaf && leaf.first==out.leaves[0].leaf.first : restarted==step);
    result[i]=out;
}

struct NegateXY {
    __device__ void operator()(double& x,double& y) const {
        if (isfinite(x)) x=-x;
        if (isfinite(y)) y=-y;
    }
};
__global__ void transform_rows(cugeo_geometry_cuda_cpp_wkb_view view,const uint64_t* offsets,uint8_t* output,
                               uint32_t* status,bool sparse) {
    const uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (row>=view.rows) return;
    const bool demand=!sparse || row%3!=0;
    status[row]=cugeo_geometry_cuda::wkb::transform_xy(view,row,demand,
        cugeo_geometry_cuda::wkb::MutableRow{output+offsets[row],offsets[row+1]-offsets[row]},NegateXY{});
}
struct ReplaceXY {
    __device__ void operator()(double& x,double& y) const { x=0;y=0; }
};
struct Guard {
    cugeo_geometry_cuda_cpp_wkb_view view;
    cugeo_geometry_cuda::wkb::MutableRow destination;
    uint64_t row=0;
    bool demanded=true,replace=false;
};
__global__ void transform_guards(const Guard* guards,unsigned count,uint32_t* status) {
    const unsigned i=threadIdx.x;
    if (i>=count) return;
    const auto guard=guards[i];
    status[i]=guard.replace
        ? cugeo_geometry_cuda::wkb::transform_xy(guard.view,guard.row,guard.demanded,guard.destination,ReplaceXY{})
        : cugeo_geometry_cuda::wkb::transform_xy(guard.view,guard.row,guard.demanded,guard.destination,NegateXY{});
}
// Finite unary negation changes only the sign bit of occupied XY ordinates;
// expected positions come from independently authored leaf bodies.
Bytes negated(const Case& test) {
    Bytes out=test.bytes;
    for (const auto& item:test.leaves) {
        const auto& leaf=item.leaf;
        if (!leaf.occupied) continue;
        wire::Reader reader{test.bytes};reader.pos=leaf.body;
        const auto rings=leaf.family==3 ? reader.read(4,leaf.order) : 1;
        for (uint64_t r=0;r<rings;++r) {
            const auto count=leaf.family==1 ? 1 : reader.read(4,leaf.order);
            for (uint64_t i=0;i<count;++i) {
                const auto first=reader.pos;
                for (unsigned axis=0;axis<2;++axis) {
                    const auto value=reader.read(8,leaf.order);
                    if (std::isfinite(real(value))) out[first+axis*8+(leaf.order ? 7 : 0)]^=0x80;
                }
                reader.pos=first+8*(2+(leaf.dimension&1)+(leaf.dimension>>1));
            }
        }
    }
    return out;
}

template<class T> class Device {
    T* value_=nullptr;
public:
    explicit Device(size_t n) { if (n) checked(cudaMalloc(&value_,n*sizeof(T))); }
    ~Device() { if (value_) cudaFree(value_); }
    T* get() const { return value_; }
    void reset() { if (value_) { checked(cudaFree(value_));value_=nullptr; } }
    void upload(const std::vector<T>& values,cudaStream_t stream) {
        if (!values.empty()) checked(cudaMemcpyAsync(value_,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
    }
};

void run(const std::vector<Case>& cases,bool indexed,const char* only=nullptr) {
    Bytes payload,states,families,dimensions;
    std::vector<int64_t> offsets,ends;
    std::vector<uint64_t> claims;
    for (const auto& test:cases) {
        if (indexed && test.alias_row!=UINT64_MAX) {
            offsets.push_back(offsets[test.alias_row]+int64_t(test.alias_offset));
            ends.push_back(offsets.back()+int64_t(test.bytes.size()));
        } else {
            if (indexed) payload.insert(payload.end(),3,0xa5);
            offsets.push_back(int64_t(payload.size()));
            for (auto claim:test.claims) claims.push_back(payload.size()+claim);
            payload.insert(payload.end(),test.bytes.begin(),test.bytes.end());ends.push_back(int64_t(payload.size()));
        }
        states.push_back(test.state);families.push_back(test.family);dimensions.push_back(test.dimension);
    }
    offsets.push_back(int64_t(payload.size()));
    // Invalid spans are independent of the encoded record and stay within
    // their own indexed view, so the contiguous-offset run needs no repair.
    if (indexed) for (size_t i=0;i<cases.size();++i) if (cases[i].invalid_offsets) offsets[i]=-1;
    std::vector<Request> requests;
    std::vector<size_t> expected;
    for (size_t i=cases.size();i>0;--i) {
        if (!indexed && cases[i-1].invalid_offsets) continue;
        requests.push_back({i-1});expected.push_back(i-1);
        if (indexed) { requests.push_back({i-1});expected.push_back(i-1); }
    }
    cudaStream_t stream;checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    {
        Device<uint8_t> p(payload.size()),s(states.size()),f(families.size()),d(dimensions.size());
        Device<int64_t> o(offsets.size()),e(ends.size());Device<uint64_t> c(claims.size()),totals(2);
        Device<Request> q(requests.size()+8);Device<Result> r(requests.size()+8);
        // read_rows stores Result fields, not their padding; every byte copied back is defined.
        checked(cudaMemsetAsync(r.get(),0,(requests.size()+8)*sizeof(Result),stream));
        const std::vector<uint64_t> counts{payload.size(),claims.size()};
        p.upload(payload,stream);s.upload(states,stream);f.upload(families,stream);d.upload(dimensions,stream);
        o.upload(offsets,stream);e.upload(ends,stream);c.upload(claims,stream);totals.upload(counts,stream);
        cugeo_geometry_cuda_cpp_wkb_view view{};
        view.rows=cases.size();view.offsets=o.get();view.offsets_bytes=offsets.size()*8;
        view.ends=indexed ? e.get() : nullptr;view.payload=p.get();view.payload_bytes=payload.size();
        view.states=s.get();view.states_bytes=states.size();view.families=f.get();view.families_bytes=families.size();
        view.dimensions=d.get();view.dimensions_bytes=dimensions.size();view.nan_points=c.get();view.nan_points_bytes=claims.size()*8;
        view.payload_size=totals.get();view.nan_points_count=totals.get()+1;
        // Absent and undemanded requests carry no readable view. The demanded
        // controls use that same view and must return errors, not End.
        const auto ordinary=requests.size();
        requests.insert(requests.end(),{{0,false,1},{UINT64_MAX,true,1},{0,true,1},
            {uint64_t(cases.size()),true,0},{0,true,2},{0,true,3},{0,true,4}});
        q.upload(requests,stream);
        read_rows<<<(requests.size()+63)/64,64,0,stream>>>(view,q.get(),unsigned(requests.size()),r.get());
        checked(cudaGetLastError());
        std::vector<Result> results(requests.size());Bytes retained(payload.size());
        checked(cudaMemcpyAsync(results.data(),r.get(),results.size()*sizeof(Result),cudaMemcpyDeviceToHost,stream));
        checked(cudaMemcpyAsync(retained.data(),p.get(),payload.size(),cudaMemcpyDeviceToHost,stream));
        checked(cudaStreamSynchronize(stream));
        expect(retained==payload,"borrowing/aliasing leaves source bytes immutable");
        for (size_t i=0;i<ordinary;++i) {
            const auto& test=cases[expected[i]];const auto& actual=results[i];
            expect(actual.status==test.error,test.name+": checked status "+std::to_string(actual.status)+" expected "+std::to_string(test.error));
            expect(actual.stable && actual.reusable,test.name+": End/error is distinct, sticky and resettable");
            if (test.error) continue;
            expect(actual.count==test.leaves.size(),test.name+": ordered leaf count");
            for (size_t j=0;j<test.leaves.size();++j) {
                const auto& a=actual.leaves[j];auto b=test.leaves[j];
                b.leaf.first+=uint64_t(offsets[expected[i]]);b.leaf.last+=uint64_t(offsets[expected[i]]);
                b.leaf.body+=uint64_t(offsets[expected[i]]);
                expect(a.leaf.first==b.leaf.first && a.leaf.last==b.leaf.last && a.leaf.body==b.leaf.body && a.leaf.family==b.leaf.family &&
                    a.leaf.dimension==b.leaf.dimension && a.leaf.order==b.leaf.order && a.leaf.occupied==b.leaf.occupied,
                    test.name+": typed span/order/occupancy at leaf "+std::to_string(j));
                expect(a.digest==b.digest && a.edges==b.edges && a.origin==b.origin,
                    test.name+": ordinate bits, edge boundaries and shell/hole origin location");
            }
        }
        const uint32_t protection[]{0,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_EXTRACT_RANGE,CUGEO_GEOMETRY_CUDA_CPP_STREAM_EXTRACT_RANGE,
            CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL};
        for (size_t i=0;i<std::size(protection);++i) {
            const auto& actual=results[ordinary+i];
            expect(actual.status==protection[i] && actual.count==0 && actual.stable && actual.reusable,"absent/demanded protection "+std::to_string(i));
        }
        Device<int64_t> bounds(3);
        const std::vector<int64_t> bound_values{offsets[0],offsets[0]-1,int64_t(payload.size()+1)};
        bounds.upload(bound_values,stream);
        bool matched=false;
        auto guard=[&](const char* name,cugeo_geometry_cuda_cpp_wkb_view input,uint64_t row,uint32_t status) {
            if (only && std::strcmp(only,name)) return;
            matched=true;++protections;
            const std::vector<Request> selected{{row}};
            q.upload(selected,stream);
            read_rows<<<1,64,0,stream>>>(input,q.get(),1,r.get());
            checked(cudaGetLastError());
            Result actual{};
            checked(cudaMemcpyAsync(&actual,r.get(),sizeof(actual),cudaMemcpyDeviceToHost,stream));
            checked(cudaStreamSynchronize(stream));
            expect(actual.status==status && actual.count==0 && actual.stable && actual.reusable,
                std::string(name)+": checked protection status "+std::to_string(actual.status)+" expected "+std::to_string(status));
        };
        auto bad=view;bad.states=nullptr;
        guard("missing-states",bad,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.states_bytes=1;
        guard("short-states",bad,1,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.offsets=nullptr;
        guard("missing-offsets",bad,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.families=nullptr;
        guard("missing-families",bad,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.dimensions=nullptr;
        guard("missing-dimensions",bad,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.families_bytes=1;
        guard("short-families",bad,1,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.dimensions_bytes=1;
        guard("short-dimensions",bad,1,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.offsets_bytes=8;
        guard("short-offsets",bad,1,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.ends=nullptr;bad.offsets_bytes=8;
        guard("missing-next-offset",bad,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.nan_points=nullptr;
        guard("missing-claims",bad,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        bad=view;bad.offsets=bounds.get();bad.ends=bounds.get()+1;
        guard("inverted-span",bad,0,CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS);
        bad=view;bad.offsets=bounds.get();bad.ends=bounds.get()+2;
        guard("overlong-span",bad,0,CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS);
        bad=view;bad.payload=nullptr;
        guard("missing-payload",bad,0,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
        expect(matched,"unknown protection request");
        std::vector<uint64_t> output_offsets{0};Bytes seeded;
        for (const auto& test:cases) {
            seeded.insert(seeded.end(),test.bytes.begin(),test.bytes.end());output_offsets.push_back(seeded.size());
        }
        Device<uint64_t> positions(output_offsets.size());positions.upload(output_offsets,stream);
        Device<uint8_t> transformed(seeded.size());Device<uint32_t> transformed_status(cases.size());
        Bytes retained_output;
        for (bool sparse:{false,true}) {
            transformed.upload(seeded,stream);
            transform_rows<<<(cases.size()+63)/64,64,0,stream>>>(view,positions.get(),transformed.get(),transformed_status.get(),sparse);
            checked(cudaGetLastError());
            Bytes bytes(seeded.size());std::vector<uint32_t> status(cases.size());
            checked(cudaMemcpyAsync(bytes.data(),transformed.get(),bytes.size(),cudaMemcpyDeviceToHost,stream));
            checked(cudaMemcpyAsync(status.data(),transformed_status.get(),status.size()*4,cudaMemcpyDeviceToHost,stream));
            checked(cudaStreamSynchronize(stream));
            retained_output=bytes;
            for (size_t i=0;i<cases.size();++i) {
                // The contiguous view has valid offsets for the indexed-only
                // negative-offset case; its encoded Point is otherwise valid.
                const auto error=!indexed && cases[i].invalid_offsets ? 0 : cases[i].error;
                const bool demanded=!sparse || i%3!=0;
                expect(status[i]==(demanded ? error : 0),cases[i].name+": transform demand/status");
                if (demanded && error) continue;
                const auto expected=demanded && cases[i].state ? negated(cases[i]) : cases[i].bytes;
                expect(std::equal(expected.begin(),expected.end(),bytes.begin()+output_offsets[i]),
                    cases[i].name+": transformed XY, exact Z/M, headers and empty bytes");
            }
        }
        uint64_t null_row=UINT64_MAX,empty_row=UINT64_MAX;
        for (size_t i=0;i<cases.size();++i) {
            if (cases[i].error) continue;
            if (cases[i].state==CUGEO_GEOMETRY_CUDA_NULL) null_row=i;
            if (cases[i].state==CUGEO_GEOMETRY_CUDA_EMPTY && cases[i].family==1) empty_row=i;
        }
        expect(null_row!=UINT64_MAX && empty_row!=UINT64_MAX,"NULL and typed EMPTY transform controls exist");
        Device<uint8_t> empty_output(cases[empty_row].bytes.size());empty_output.upload(cases[empty_row].bytes,stream);
        std::vector<Guard> guards(7);
        for (auto& guard:guards) { guard.view=view;guard.destination={transformed.get(),cases[0].bytes.size()}; }
        guards[0].destination.bytes=0;
        guards[1].destination.payload=nullptr;
        guards[2].destination.payload=p.get()+offsets[0];
        guards[3]={};guards[3].demanded=false;
        guards[4]={};guards[4].row=UINT64_MAX;
        guards[5]={};guards[5].view.rows=1;guards[5].view.states=s.get()+null_row;guards[5].view.states_bytes=1;
        guards[6].row=empty_row;guards[6].replace=true;
        guards[6].destination={empty_output.get(),cases[empty_row].bytes.size()};
        Device<Guard> guard_rows(guards.size());guard_rows.upload(guards,stream);
        Device<uint32_t> refused(guards.size());
        transform_guards<<<1,32,0,stream>>>(guard_rows.get(),unsigned(guards.size()),refused.get());
        checked(cudaGetLastError());
        uint32_t failures[7]{};
        Bytes kept_empty(cases[empty_row].bytes.size());
        checked(cudaMemcpyAsync(kept_empty.data(),empty_output.get(),kept_empty.size(),cudaMemcpyDeviceToHost,stream));
        checked(cudaMemcpyAsync(failures,refused.get(),sizeof(failures),cudaMemcpyDeviceToHost,stream));
        checked(cudaMemcpyAsync(retained.data(),p.get(),payload.size(),cudaMemcpyDeviceToHost,stream));
        checked(cudaStreamSynchronize(stream));
        const uint32_t expected_failures[]{CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_CAPACITY,CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL,
            CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL,0,0,0,0};
        expect(kept_empty==cases[empty_row].bytes,"EMPTY Point bytes are not passed to an arbitrary XY transform");
        for (size_t i=0;i<std::size(failures);++i)
            expect(failures[i]==expected_failures[i],"transform output/demand protection "+std::to_string(i)+
                ": status "+std::to_string(failures[i])+" expected "+std::to_string(expected_failures[i]));
        expect(retained==payload,"XY transform preserves immutable aliased source bytes");
        p.reset();
        Bytes detached(seeded.size());
        checked(cudaMemcpyAsync(detached.data(),transformed.get(),detached.size(),cudaMemcpyDeviceToHost,stream));
        checked(cudaStreamSynchronize(stream));
        expect(detached==retained_output,"owned transform bytes remain readable after input release");
    }
    checked(cudaStreamDestroy(stream));
}

std::vector<Case> corpus() {
    std::vector<Case> cases;
    for (const auto& row:fixture_rows) cases.push_back(captured(row));
    const auto parent=cases.front();
    auto shared=parent;shared.name="shared-record";shared.alias_row=0;cases.push_back(shared);
    for (const auto& member:parent.leaves) {
        Case subspan;subspan.name="member-subspan/"+std::to_string(member.leaf.first);
        subspan.bytes={parent.bytes.begin()+member.leaf.first,parent.bytes.begin()+member.leaf.last};
        subspan.family=uint8_t(member.leaf.family);subspan.dimension=uint8_t(member.leaf.dimension);
        subspan.state=member.leaf.occupied ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        subspan.alias_row=0;subspan.alias_offset=member.leaf.first;
        auto relative=member;relative.leaf.body-=member.leaf.first;
        relative.leaf.first=0;relative.leaf.last=subspan.bytes.size();
        subspan.leaves={relative};cases.push_back(std::move(subspan));
    }
    // The first row is non-NULL; failure gates and dynamic capacities are
    // exercised before any record access in read_rows.
    expect(cases.front().state==CUGEO_GEOMETRY_CUDA_NONEMPTY,"demanded protection has a present operand");
    for (unsigned dim=0;dim<4;++dim) for (bool little:{false,true}) for (bool iso:{false,true}) {
        for (unsigned family=1;family<=7;++family) {
            const auto name=std::to_string(family)+"/"+std::to_string(dim)+"/"+std::to_string(little)+"/"+std::to_string(iso);
            cases.push_back(authored(name,shape(family,dim),little,iso,!iso));
            cases.push_back(authored(name+"/empty",shape(family,dim,true),little,iso,!iso));
        }
        cases.push_back(authored("claimed-NaN",shape(4,dim),little,iso,true,true,true));
    }
    const auto named_source=cases.size()-1;
    auto named=cases.back();const auto claimed=named.leaves.front();
    named.name="claimed-NaN-subspan";named.alias_row=named_source;named.alias_offset=claimed.leaf.first;
    named.bytes={named.bytes.begin()+claimed.leaf.first,named.bytes.begin()+claimed.leaf.last};
    named.family=1;named.claims={0};
    auto relative=claimed;relative.leaf.body-=claimed.leaf.first;
    relative.leaf.first=0;relative.leaf.last=named.bytes.size();named.leaves={relative};
    cases.push_back(std::move(named));
    auto shell=shape(3,0);shell.rings.resize(1);
    cases.push_back(authored("polygon-origin-interior",shell));
    shell.rings[0]={{point(0,0,0),point(2,0,0),point(2,2,0),point(0,0,0)}};
    cases.push_back(authored("polygon-origin-boundary",shell));
    // No recursive host tree is built for the adversarial depth.
    auto deep=authored("depth-65536",shape(1,0),false,false,false);
    Bytes prefix;
    for (unsigned i=0;i<65536;++i) { word(prefix,i&1,1,true);word(prefix,7,4,i&1);word(prefix,1,4,i&1); }
    deep.bytes.insert(deep.bytes.begin(),prefix.begin(),prefix.end());deep.family=7;
    deep.leaves[0].leaf.first+=prefix.size();deep.leaves[0].leaf.last+=prefix.size();deep.leaves[0].leaf.body+=prefix.size();cases.push_back(deep);
    Case null;null.name="opaque-NULL";null.bytes={255,0,4};cases.push_back(null);
    auto bad=[&](const char* name,uint32_t error) -> Case& {
        cases.push_back(authored(name,shape(1,0)));cases.back().error=error;return cases.back();
    };
    bad("invalid-order",CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER).bytes[0]=2;
    bad("short-header",CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED).bytes.resize(4);
    bad("short-SRID",CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED).bytes.resize(7);
    bad("short-point",CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED).bytes.pop_back();
    bad("trailing-byte",CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES).bytes.push_back(0);
    bad("family-metadata",CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL).family=2;
    bad("dimension-metadata",CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL).dimension=1;
    bad("state-metadata",CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL).state=CUGEO_GEOMETRY_CUDA_EMPTY;
    bad("invalid-state",CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL).state=3;
    bad("invalid-offsets",CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS).invalid_offsets=true;
    bad("unsupported-family",CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY).bytes[1]=8;
    auto& unsupported=bad("double-dimension",CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION);
    unsupported.bytes[1]=0xe9;unsupported.bytes[2]=3;unsupported.bytes[4]|=0x80;
    bad("finite-point-claim",CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL).claims={0};
    bad("unconsumed-claim",CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL).claims={10};
    auto duplicate=authored("duplicate-claim",shape(1,0,true),true,false,false,false,true);
    duplicate.claims.push_back(0);duplicate.error=CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL;cases.push_back(duplicate);
    auto broken=[&](const char* name,wire::Tree t,uint32_t error) -> Case& {
        cases.push_back(authored(name,std::move(t),true,false,false,false));cases.back().error=error;return cases.back();
    };
    auto single=shape(2,0);single.rings[0].resize(1);
    cases.push_back(authored("one-point-line",single,true,false,false,false));
    auto ring=shape(3,0);ring.rings[0].pop_back();broken("unclosed-ring",ring,CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED);
    ring.rings[0].resize(3);broken("short-ring",ring,CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS);
    auto multi=shape(4,0);multi.members[0]=shape(2,0);broken("member-family",multi,CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH);
    multi=shape(4,0);multi.members[1]=shape(1,1);broken("member-dimension",multi,CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH);
    auto& count=broken("oversized-collection",shape(7,0,true),CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
    count.bytes[5]=255;
    auto& late=broken("late-member-truncation",shape(4,0),CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);late.bytes.pop_back();
    return cases;
}
}
int main(int argc,char** argv) {
    try {
        expect(argc==1 || (argc==3 && !std::strcmp(argv[1],"--protection")),"usage: wkb_leaf [--protection NAME]");
        const char* only=argc==3 ? argv[2] : nullptr;
        const auto cases=corpus();run(cases,true,only);run(cases,false,only);
        std::printf("WKB leaves: %zu cases, indexed aliases and contiguous rows, %zu protections, %zu assertions\n",
            cases.size(),protections,assertions);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"WKB leaves: %s\n",e.what());return 1; }
}
