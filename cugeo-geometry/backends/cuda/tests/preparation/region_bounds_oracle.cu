// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Row and part bounds of preparation/region_bounds.cuh against the oracle kept
// here: one CUB segmented reduction of the vertices' outward fp32 envelopes
// per row and one per part, with the empty box as the initial value and an
// absent or partless row empty. Every box must equal the oracle's bitwise.
#include "preparation/region_bounds.cuh"
#include <cub/device/device_segmented_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::RegionView;

namespace oracle {
uint64_t cases=0,checks=0,rows_checked=0,parts_checked=0;
void check(cudaError_t status) { if (status) throw std::runtime_error(cudaGetErrorString(status)); }
void expect(bool value,const std::string& why) { ++checks; if (!value) throw std::runtime_error(why); }

struct Envelope {
    RegionView z;
    __device__ Box operator()(uint64_t vertex) const {
        return cugeo_geometry_cuda::geometry::point_box(cugeo_geometry_cuda::geometry::xy(z,vertex,0),cugeo_geometry_cuda::geometry::xy(z,vertex,1));
    }
};
struct RowBegin {
    RegionView z;
    __device__ uint64_t operator()(uint64_t row) const {
        if (z.states[row]!=2 || z.row_parts[row]==z.row_parts[row+1]) return 0;
        return z.ring_coordinates[z.part_rings[z.row_parts[row]]];
    }
};
struct RowEnd {
    RegionView z;
    __device__ uint64_t operator()(uint64_t row) const {
        if (z.states[row]!=2 || z.row_parts[row]==z.row_parts[row+1]) return 0;
        return z.ring_coordinates[z.part_rings[z.row_parts[row+1]]];
    }
};
struct PartBegin {
    RegionView z;
    __device__ uint64_t operator()(uint64_t part) const { return z.ring_coordinates[z.part_rings[part]]; }
};
struct PartEnd {
    RegionView z;
    __device__ uint64_t operator()(uint64_t part) const { return z.ring_coordinates[z.part_rings[part+1]]; }
};
template<class Begin,class End>
void reduce(const RegionView& z,uint64_t segments,Begin begin,End end,Box* out,cudaStream_t stream) {
    if (!segments) return;
    const thrust::counting_iterator<uint64_t> index(0);
    const auto vertices=thrust::make_transform_iterator(index,Envelope{z});
    const auto begins=thrust::make_transform_iterator(index,begin);
    const auto ends=thrust::make_transform_iterator(index,end);
    const Box empty{INFINITY,INFINITY,-INFINITY,-INFINITY};
    size_t bytes=0;
    check(cub::DeviceSegmentedReduce::Reduce(nullptr,bytes,vertices,out,int64_t(segments),begins,ends,
                                             cugeo_geometry_cuda::preparation::MergeBounds{},empty,stream));
    void* scratch=nullptr;
    check(cudaMallocAsync(&scratch,bytes,stream));
    check(cub::DeviceSegmentedReduce::Reduce(scratch,bytes,vertices,out,int64_t(segments),begins,ends,
                                             cugeo_geometry_cuda::preparation::MergeBounds{},empty,stream));
    check(cudaFreeAsync(scratch,stream));
}

// Coordinates that probe the outward rounding: +-0, subnormals, ordinates past
// FLT_MAX, neighbours of float-representable doubles and ordinary magnitudes.
double ordinate(std::mt19937_64& random) {
    const auto pick=random()%10;
    const double unit=double(random()%2000001)/1000000.0-1.0;
    switch (pick) {
    case 0: return random()%2 ? 0.0 : -0.0;
    case 1: return std::ldexp(unit,-1060);
    case 2: return std::ldexp(unit,129+int(random()%800));
    case 3: return std::nextafter(double(float(unit*1000)),random()%2 ? INFINITY : -INFINITY);
    case 4: return unit*1e-30;
    default: return unit*std::ldexp(1.0,int(random()%40)-10);
    }
}

struct Regions {
    unsigned stride;
    std::mt19937_64 random;
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0},part_rings{0},ring_coordinates{0};
    std::vector<uint8_t> states;
    Regions(unsigned s,uint64_t seed):stride(s),random(seed) {}
    void ring(uint64_t vertices) {
        for (uint64_t i=0;i<vertices;++i) {
            coordinates.push_back(ordinate(random)); coordinates.push_back(ordinate(random));
            // The pass reads only x and y; Z and M must never reach a box.
            if (stride==4) { coordinates.push_back(std::numeric_limits<double>::quiet_NaN()); coordinates.push_back(INFINITY); }
        }
        ring_coordinates.push_back(coordinates.size()/stride);
    }
    void part(const std::vector<uint64_t>& rings) {
        for (auto n:rings) ring(n);
        part_rings.push_back(ring_coordinates.size()-1);
    }
    // A part whose vertices step along one line, continuing the previous
    // line part's steps: its first and last vertices hold its box, and any
    // vertex read past either end widens it.
    uint64_t step=0;
    void line_part(const std::vector<uint64_t>& rings) {
        for (auto n:rings) {
            for (uint64_t i=0;i<n;++i) {
                const double v=double(++step);
                coordinates.push_back(v); coordinates.push_back(-v);
                if (stride==4) { coordinates.push_back(std::numeric_limits<double>::quiet_NaN()); coordinates.push_back(INFINITY); }
            }
            ring_coordinates.push_back(coordinates.size()/stride);
        }
        part_rings.push_back(ring_coordinates.size()-1);
    }
    // A part of ordinates in [-0.5,0.5], which place can widen at chosen
    // vertices.
    void inner_part(const std::vector<uint64_t>& rings) {
        for (auto n:rings) {
            for (uint64_t i=0;i<n;++i) {
                coordinates.push_back(double(random()%1000001)/1000000.0-0.5);
                coordinates.push_back(double(random()%1000001)/1000000.0-0.5);
                if (stride==4) { coordinates.push_back(std::numeric_limits<double>::quiet_NaN()); coordinates.push_back(INFINITY); }
            }
            ring_coordinates.push_back(coordinates.size()/stride);
        }
        part_rings.push_back(ring_coordinates.size()-1);
    }
    void place(uint64_t vertex,double x,double y) { coordinates[vertex*stride]=x; coordinates[vertex*stride+1]=y; }
    uint64_t part_begin(uint64_t part) const { return ring_coordinates[part_rings[part]]; }
    uint64_t part_end(uint64_t part) const { return ring_coordinates[part_rings[part+1]]; }
    void row(uint8_t state) { states.push_back(state); row_parts.push_back(part_rings.size()-1); }
    uint64_t rows() const { return states.size(); }
    uint64_t parts() const { return part_rings.size()-1; }
};

struct Device {
    std::vector<void*> blocks;
    cudaStream_t stream;
    explicit Device(cudaStream_t s):stream(s) {}
    ~Device() { cudaStreamSynchronize(stream); for (auto* p:blocks) cudaFree(p); }
    template<class T> T* allocate(uint64_t count) {
        void* p=nullptr; check(cudaMalloc(&p,count ? count*sizeof(T) : 1)); blocks.push_back(p); return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& host) {
        auto* p=allocate<T>(host.size());
        if (!host.empty()) check(cudaMemcpyAsync(p,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
        return p;
    }
};
std::vector<Box> download(const Box* from,uint64_t count,cudaStream_t stream) {
    std::vector<Box> out(count);
    check(cudaMemcpyAsync(out.data(),from,count*sizeof(Box),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    return out;
}
bool same(const std::vector<Box>& a,const std::vector<Box>& b) {
    return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(Box)));
}

// Runs the pass with part boxes kept and for rows only (each row over its
// vertices), at the default grid, at
// one block per grid (so every grid-stride and long-segment claim loop takes
// more items than blocks) and at five blocks (so a handful of long segments
// split into tiles that do not divide the grid), and compares each with the
// oracle.
void compare(const std::string& name,const Regions& g,cudaStream_t stream) {
    Device d(stream);
    RegionView z{};
    z.rows=g.rows(); z.parts=g.parts(); z.rings=g.ring_coordinates.size()-1;
    z.vertices=g.coordinates.size()/g.stride; z.coordinate_stride=g.stride;
    z.coordinates=d.upload(g.coordinates); z.row_parts=d.upload(g.row_parts); z.part_rings=d.upload(g.part_rings);
    z.ring_coordinates=d.upload(g.ring_coordinates); z.states=d.upload(g.states);
    auto* expected_rows=d.allocate<Box>(z.rows); auto* expected_parts=d.allocate<Box>(z.parts);
    reduce(z,z.rows,RowBegin{z},RowEnd{z},expected_rows,stream);
    reduce(z,z.parts,PartBegin{z},PartEnd{z},expected_parts,stream);
    const auto rows_oracle=download(expected_rows,z.rows,stream),parts_oracle=download(expected_parts,z.parts,stream);
    const Box canary{123.5f,-17.0f,2.0f,-3.0f};
    expect(cugeo_geometry_cuda::preparation::region_bounds_scratch_bytes(z,false)<=cugeo_geometry_cuda::preparation::region_bounds_scratch_bytes(z,true),
           name+": row bounds alone take more scratch than row and part bounds together, so they materialize part boxes");
    for (bool kept:{true,false}) {
        for (unsigned limit:{0u,1u,5u}) {
            std::vector<Box> initial_rows(z.rows+2,canary),initial_parts(z.parts+2,canary);
            auto* rows=d.upload(initial_rows); auto* parts=d.upload(initial_parts);
            const auto bytes=cugeo_geometry_cuda::preparation::region_bounds_scratch_bytes(z,kept);
            void* scratch=bytes ? d.allocate<unsigned char>(bytes) : nullptr;
            check(cugeo_geometry_cuda::preparation::region_bounds(scratch,z,rows+1,kept ? parts+1 : nullptr,stream,
                                                    [] { check(cudaGetLastError()); },limit));
            const auto label=name+(kept ? " kept" : " rows only")+" grid limit "+std::to_string(limit)+": ";
            auto row_boxes=download(rows,z.rows+2,stream),part_boxes=download(parts,z.parts+2,stream);
            expect(!std::memcmp(&row_boxes.front(),&canary,sizeof(Box)) && !std::memcmp(&row_boxes.back(),&canary,sizeof(Box)),
                   label+"a row box was written outside the rows");
            expect(same(std::vector<Box>(row_boxes.begin()+1,row_boxes.end()-1),rows_oracle),
                   label+"row boxes differ bitwise from the CUB reduction over each row's vertices");
            if (kept) {
                expect(!std::memcmp(&part_boxes.front(),&canary,sizeof(Box)) && !std::memcmp(&part_boxes.back(),&canary,sizeof(Box)),
                       label+"a part box was written outside the parts");
                expect(same(std::vector<Box>(part_boxes.begin()+1,part_boxes.end()-1),parts_oracle),
                       label+"part boxes differ bitwise from the CUB reduction over each part's vertices");
                parts_checked+=z.parts;
            } else {
                expect(same(part_boxes,initial_parts),label+"part boxes were written though the caller kept none");
            }
            rows_checked+=z.rows;
        }
    }
    ++cases;
}

// Rows of one part of one ring, as tessellations are, with NULL rows (state
// 0), EMPTY rows (state 1, and present rows without parts or whose part has
// no rings) and a NULL row whose part still has vertices.
Regions single_parts(unsigned stride,uint64_t rows) {
    Regions g(stride,0x5eed0001+stride);
    for (uint64_t r=0;r<rows;++r) {
        if (r%13==3) { g.row(0); continue; }
        if (r%17==4) { g.row(1); continue; }
        if (r%19==5) { g.row(2); continue; }
        if (r%23==6) { g.part({}); g.row(2); continue; }
        if (r%29==7) { g.part({7}); g.row(0); continue; }
        g.part({7}); g.row(2);
    }
    return g;
}
// Rows of many parts and rings, with part and row lengths on both sides of
// one lane's and one warp's share, and parts and rows past one warp's share.
Regions mixed(unsigned stride) {
    using cugeo_geometry_cuda::preparation::region_bounds_detail::kLaneLength;
    using cugeo_geometry_cuda::preparation::region_bounds_detail::kWarpLength;
    Regions g(stride,0x5eed0100+stride);
    const uint64_t lengths[]={0,1,2,kLaneLength-1,kLaneLength,kLaneLength+1,kWarpLength-1,kWarpLength,
                              kWarpLength+1,3*kWarpLength+5,100003};
    for (auto n:lengths) { g.part({n}); g.row(2); }
    for (auto n:lengths) { g.part({n/3,n/3,n-2*(n/3)}); g.row(2); }
    for (uint64_t r=0;r<200;++r) {
        const auto parts=1+g.random()%70;
        for (uint64_t p=0;p<parts;++p) {
            std::vector<uint64_t> rings(1+g.random()%3);
            for (auto& n:rings) n=g.random()%40;
            g.part(rings);
        }
        g.row(r%11==0 ? 0 : 2);
    }
    for (auto parts:{kLaneLength,kLaneLength+1,kWarpLength,kWarpLength+1,2*kWarpLength+7}) {
        for (uint64_t p=0;p<parts;++p) g.part({1+g.random()%5});
        g.row(2);
    }
    g.part({kWarpLength+9}); g.row(0);
    return g;
}
// Rows of one short part of 1 to kLaneLength vertices over one or two
// rings, so the short parts of one warp span several staging rounds; then
// rows of many short parts.
Regions short_parts(unsigned stride) {
    using cugeo_geometry_cuda::preparation::region_bounds_detail::kLaneLength;
    Regions g(stride,0x5eed0300+stride);
    for (uint64_t r=0;r<4096;++r) {
        const auto n=r<2048 ? kLaneLength : 1+r%kLaneLength;
        if (r%5==0) g.part({n/2,n-n/2}); else g.part({n});
        g.row(r%41==0 ? 0 : 2);
    }
    for (uint64_t r=0;r<1024;++r) {
        for (uint64_t p=0;p<1+r%kLaneLength;++p) g.part({1+g.random()%kLaneLength});
        g.row(2);
    }
    return g;
}
// Many long parts and rows, so each claim loop takes many items.
Regions long_segments(unsigned stride) {
    using cugeo_geometry_cuda::preparation::region_bounds_detail::kWarpLength;
    Regions g(stride,0x5eed0200+stride);
    for (unsigned r=0;r<40;++r) { g.part({kWarpLength+1+r}); g.row(2); }
    for (unsigned r=0;r<12;++r) {
        for (uint64_t p=0;p<kWarpLength+1+r;++p) g.part({1});
        g.row(2);
    }
    return g;
}
// A NONEMPTY MultiPolygon row whose parts are ringless but one, with a single
// small ring: a row longer than a warp's share in parts but not in vertices,
// so with part boxes kept only the rows' term sizes the long-segment list.
Regions ringless_parts(unsigned stride) {
    using cugeo_geometry_cuda::preparation::region_bounds_detail::kWarpLength;
    Regions g(stride,0x5eed0400+stride);
    for (uint64_t p=0;p<kWarpLength+52;++p) g.part({});
    g.part({4});
    g.row(2);
    g.part({5}); g.row(2);
    return g;
}
// Fewer long parts and rows than any GPU's resident blocks, of unequal
// lengths, one over several rings, with vertices along one line: the long
// kernel splits each into tiles over the grid, some ending past a shorter
// segment's end, and a tile that drops or reads past a segment's end vertex
// changes its box.
Regions few_long(unsigned stride) {
    using cugeo_geometry_cuda::preparation::region_bounds_detail::kWarpLength;
    Regions g(stride,0x5eed0500+stride);
    for (uint64_t n:{uint64_t(150001),kWarpLength+1,uint64_t(40961)}) { g.line_part({n}); g.row(2); }
    g.line_part({70000,3,9001}); g.row(2);
    for (uint64_t p=0;p<3*kWarpLength+17;++p) g.part({1+g.random()%3});
    g.row(2);
    return g;
}
// The interior tile seams of a listed segment [begin,end) of `count` listed
// segments at grid limit `limit`: the long kernel's grid from region_bounds'
// own helper and capacity, then its tile count and tile share.
template<class Kernel>
std::vector<uint64_t> seams(Kernel kernel,uint64_t capacity,uint64_t count,uint64_t begin,uint64_t end,unsigned limit) {
    namespace detail=cugeo_geometry_cuda::preparation::region_bounds_detail;
    unsigned blocks=0;
    check(detail::grid(kernel,detail::kLargeBlock,capacity,limit,blocks));
    const uint64_t tiles=count>=blocks ? 1 : (blocks+count-1)/count;
    const uint64_t share=(end-begin+tiles-1)/tiles;
    std::vector<uint64_t> out;
    for (uint64_t k=1;k<tiles && begin+k*share<end;++k) out.push_back(begin+k*share);
    return out;
}
// Gives the elements on both sides of each seam a box side that no other
// element of the segment reaches, so a tile that drops or rereads an element
// at a seam changes the box: both axes for one seam, an axis each for two.
void mark(Regions& g,const std::vector<uint64_t>& at,uint64_t (*vertex)(const Regions&,uint64_t),const std::string& what) {
    expect(!at.empty() && at.size()<=2,"tile seams: "+what+" has "+std::to_string(at.size())+
           " interior tile seams at grid limit 5; the case marks one or two");
    for (size_t k=0;k<at.size();++k) {
        const double far=100.0+double(k);
        const bool x=at.size()==1 || k==0,y=at.size()==1 || k==1;
        g.place(vertex(g,at[k]-1),x ? -far : 0.0,y ? -far : 0.0);
        g.place(vertex(g,at[k]),x ? far : 0.0,y ? far : 0.0);
    }
}
// Three long parts in rows of their own, one over two rings, and one row of
// more than a warp's share of single-vertex parts. At grid limit 5 the long
// kernel splits each into tiles; the elements on both sides of every interior
// seam, placed from the kernel's own grid and tile arithmetic, each hold a
// side of their segment's box.
Regions tile_seams(unsigned stride) {
    namespace detail=cugeo_geometry_cuda::preparation::region_bounds_detail;
    using detail::kWarpLength;
    constexpr unsigned limit=5;
    Regions g(stride,0x5eed0600+stride);
    for (uint64_t n:{uint64_t(30001),uint64_t(9001)}) { g.inner_part({n}); g.row(2); }
    g.inner_part({12000,5}); g.row(2);
    for (uint64_t p=0;p<3*kWarpLength+50;++p) g.inner_part({1});
    g.row(2);
    const uint64_t vertices=g.coordinates.size()/stride,parts=g.parts();
    std::vector<uint64_t> long_parts,long_rows;
    for (uint64_t p=0;p<parts;++p) if (g.part_end(p)-g.part_begin(p)>kWarpLength) long_parts.push_back(p);
    for (uint64_t r=0;r<g.rows();++r) if (g.row_parts[r+1]-g.row_parts[r]>kWarpLength) long_rows.push_back(r);
    for (auto p:long_parts) {
        mark(g,seams(detail::long_segment_bounds<detail::PartVertices>,vertices/(kWarpLength+1),long_parts.size(),
                     g.part_begin(p),g.part_end(p),limit),
             [](const Regions&,uint64_t v) { return v; },"part "+std::to_string(p));
    }
    for (auto r:long_rows) {
        mark(g,seams(detail::long_segment_bounds<detail::RowParts>,parts/(kWarpLength+1),long_rows.size(),
                     g.row_parts[r],g.row_parts[r+1],limit),
             [](const Regions& h,uint64_t p) { return h.part_begin(p); },"row "+std::to_string(r));
    }
    return g;
}
// Rows of one part of exactly kWarpLength+1 vertices and no other vertices,
// so the long rows, and the long parts when part boxes are kept, fill the
// long-segment list to the capacity region_bounds sizes it at; a list one slot
// short writes past its scratch.
Regions full_list(unsigned stride) {
    namespace detail=cugeo_geometry_cuda::preparation::region_bounds_detail;
    using detail::kWarpLength;
    Regions g(stride,0x5eed0700+stride);
    for (unsigned r=0;r<64;++r) { g.part({kWarpLength+1}); g.row(2); }
    RegionView z{};
    z.rows=g.rows(); z.parts=g.parts(); z.vertices=g.coordinates.size()/stride;
    uint64_t long_rows=0,long_parts=0;
    for (uint64_t r=0;r<g.rows();++r)
        long_rows+=g.part_end(g.row_parts[r+1]-1)-g.part_begin(g.row_parts[r])>kWarpLength;
    for (uint64_t p=0;p<g.parts();++p) long_parts+=g.part_end(p)-g.part_begin(p)>kWarpLength;
    expect(long_rows==detail::long_capacity(z,false) && long_parts==detail::long_capacity(z,true),
           "full list: "+std::to_string(long_rows)+" long rows and "+std::to_string(long_parts)+
           " long parts do not fill the long-segment list's capacity of "+std::to_string(detail::long_capacity(z,false))+
           " rows only and "+std::to_string(detail::long_capacity(z,true))+" with part boxes");
    return g;
}
}

int main() {
    try {
        oracle::check(cudaSetDevice(0)); oracle::check(cudaFree(nullptr));
        cudaStream_t stream=nullptr;
        oracle::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for (unsigned stride:{2u,4u}) {
            oracle::compare("empty input",oracle::Regions(stride,1),stream);
            {
                oracle::Regions g(stride,2); g.row(0); g.row(1); g.row(2);
                oracle::compare("absent and empty rows only",g,stream);
            }
            oracle::compare("single-part rows",oracle::single_parts(stride,20000),stream);
            oracle::compare("mixed rows",oracle::mixed(stride),stream);
            oracle::compare("short parts",oracle::short_parts(stride),stream);
            oracle::compare("long segments",oracle::long_segments(stride),stream);
            oracle::compare("ringless parts",oracle::ringless_parts(stride),stream);
            oracle::compare("few long segments",oracle::few_long(stride),stream);
            oracle::compare("long tile seams",oracle::tile_seams(stride),stream);
            oracle::compare("full long-segment list",oracle::full_list(stride),stream);
        }
        oracle::check(cudaStreamDestroy(stream));
        oracle::expect(oracle::rows_checked>0 && oracle::parts_checked>0,"the oracle compared no boxes");
        std::cout<<"{\"passed\":true,\"qualification\":false,\"cases\":"<<oracle::cases<<",\"rows_checked\":"
                 <<oracle::rows_checked<<",\"parts_checked\":"<<oracle::parts_checked<<",\"assertions\":"
                 <<oracle::checks<<"}\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
