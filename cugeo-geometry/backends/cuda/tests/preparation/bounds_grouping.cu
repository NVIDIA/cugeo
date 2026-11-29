// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include CUGEO_GEOMETRY_CUDA_PREPARATION_QUERY_SOURCE
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace proof {
uint64_t cases=0,checks=0,tiles=0,rows_checked=0,peak=0,singletons=0;
void expect(bool value,const char* why) { ++checks; if (!value) throw std::runtime_error(why); }
struct Stream {
    cudaStream_t value=nullptr;
    explicit Stream(bool nondefault) { if (nondefault) check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
};
struct StreamDrain { cudaStream_t stream; ~StreamDrain() { cudaStreamSynchronize(stream); } };
Box empty() { return {INFINITY,INFINITY,-INFINITY,-INFINITY}; }
__global__ void reference_bounds_step(RegionView z,Box* bounds,uint64_t* cursors,uint64_t work,int* pending) {
    for (uint64_t r=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;r<z.rows;r+=uint64_t(gridDim.x)*blockDim.x) {
        if (z.states[r]!=2 || z.row_parts[r]==z.row_parts[r+1]) { bounds[r]=empty_box(); continue; }
        const auto begin=z.ring_coordinates[z.part_rings[z.row_parts[r]]];
        const auto end=z.ring_coordinates[z.part_rings[z.row_parts[r+1]]];
        auto done=cursors[r];
        Box b=done ? bounds[r] : empty_box();
        const auto stop=done+min(work,end-begin-done);
        for (;done<stop;++done) b=merge(b,point_box(xy(z,begin+done,0),xy(z,begin+done,1)));
        bounds[r]=b; cursors[r]=done;
        if (begin+done<end) atomicExch(pending,1);
    }
}

float directed(double x,bool upper) {
    const auto clamped=std::max(-double(FLT_MAX),std::min(double(FLT_MAX),x));
    float rounded=static_cast<float>(clamped);
    if (upper ? double(rounded)<clamped : double(rounded)>clamped)
        rounded=std::nextafter(rounded,upper ? INFINITY : -INFINITY);
    return rounded;
}
void include(Box& b,double x,double y) {
    b.xmin=std::fmin(b.xmin,directed(x,false)); b.xmax=std::fmax(b.xmax,directed(x,true));
    b.ymin=std::fmin(b.ymin,directed(y,false)); b.ymax=std::fmax(b.ymax,directed(y,true));
}
bool equal(Box a,Box b) { return a.xmin==b.xmin && a.ymin==b.ymin && a.xmax==b.xmax && a.ymax==b.ymax; }
template<class T> void upload_array(T* to,const std::vector<T>& from,cudaStream_t stream) {
    if (!from.empty()) check(cudaMemcpyAsync(to,from.data(),from.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
}

void bounds(uint64_t rows,uint64_t forced_length,uint64_t work,unsigned stride,cudaStream_t stream) {
    const uint64_t lengths[]={4,5,31,32,33,127,128,129,255,256,257};
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0},part_rings{0},ring_coordinates{0},begins(rows),ends(rows);
    std::vector<uint8_t> states(rows,2);
    for (uint64_t r=0;r<rows;++r) {
        const auto length=forced_length ? forced_length : lengths[r%11];
        begins[r]=coordinates.size()/stride;
        if (!forced_length && r%7==3) states[r]=0;
        else if (!forced_length && r%7==4) states[r]=1;
        if (states[r]==2 && (forced_length || r%7!=5)) {
            const unsigned parts=length>=16 && r%3==0 ? 2 : 1;
            for (unsigned part=0;part<parts;++part) {
                const auto part_length=length/parts+(part<length%parts);
                const unsigned rings=part_length>=16 && r%3==0 ? 2 : 1;
                for (unsigned ring=0;ring<rings;++ring) {
                    const auto n=part_length/rings+(ring<part_length%rings),begin=coordinates.size();
                    for (uint64_t i=0;i<n;++i) {
                        double x=double(r+1)*(double(i%17)-8),y=double(r+3)*(double(i%13)-6);
                        if (r%11==1) { x=i%2 ? -0.0 : 0.0; y=double(r+1); }
                        if (r%11==2) { x=std::ldexp(double(int(i%5)-2),-150); y=-x; }
                        if (r%11==6 && i==n-2) { x=std::ldexp(1.0,900);y=-x; }
                        if (r%11==8 && i==n-2) { x=std::nextafter(double(FLT_MAX),INFINITY);y=-x; }
                        if (r%11==9) { x=std::nextafter(double(r+1),i%2 ? INFINITY : -INFINITY);y=-x; }
                        if (i==n-1) { x=coordinates[begin];y=coordinates[begin+1]; }
                        coordinates.push_back(x); coordinates.push_back(y);
                        if (stride==4) { coordinates.push_back(std::numeric_limits<double>::quiet_NaN());coordinates.push_back(INFINITY); }
                    }
                    ring_coordinates.push_back(coordinates.size()/stride);
                }
                part_rings.push_back(ring_coordinates.size()-1);
            }
        }
        row_parts.push_back(part_rings.size()-1); ends[r]=coordinates.size()/stride;
    }
    sx::DeviceArena owner;
    owner.reserve(layout_bytes({coordinates.size()*8,row_parts.size()*8,part_rings.size()*8,ring_coordinates.size()*8,
        rows,(rows+2)*sizeof(Box),(rows+2)*sizeof(Box),(rows+2)*8,(rows+2)*8,4,4}),64ull<<20,0);
    StreamDrain drain{stream};
    RegionView z{};z.rows=rows;z.parts=part_rings.size()-1;z.rings=ring_coordinates.size()-1;
    z.vertices=coordinates.size()/stride;z.coordinate_stride=stride;
    auto* xy_data=owner.allocate<double>(coordinates.size()); auto* rp=owner.allocate<uint64_t>(row_parts.size());
    auto* pr=owner.allocate<uint64_t>(part_rings.size()); auto* rc=owner.allocate<uint64_t>(ring_coordinates.size());
    auto* st=owner.allocate<uint8_t>(rows);
    z.coordinates=xy_data;z.row_parts=rp;z.part_rings=pr;z.ring_coordinates=rc;z.states=st;
    upload_array(xy_data,coordinates,stream);upload_array(rp,row_parts,stream);upload_array(pr,part_rings,stream);
    upload_array(rc,ring_coordinates,stream);upload_array(st,states,stream);
    auto* old_boxes=owner.allocate<Box>(rows+2);auto* new_boxes=owner.allocate<Box>(rows+2);
    auto* old_cursors=owner.allocate<uint64_t>(rows+2);auto* old_pending=owner.allocate<int>(1);
    const Box canary{123.5f,-17.0f,2.0f,3.0f};constexpr uint64_t marker=UINT64_C(0x3141592653589793);
    std::vector<Box> initial(rows+2,canary),actual(rows+2),previous(rows+2),expected(rows,empty());
    std::vector<uint64_t> cursor_initial(rows+2,0);
    cursor_initial.front()=cursor_initial.back()=marker;
    upload_array(old_boxes,initial,stream);upload_array(new_boxes,initial,stream);
    upload_array(old_cursors,cursor_initial,stream);
    uint64_t rounds=0,max_rounds=1;
    for(uint64_t r=0;r<rows;++r) {
        const auto count=ends[r]-begins[r];max_rounds=std::max(max_rounds,count/work+uint64_t(count%work!=0));
    }
    for (;;) {
        check(cudaMemsetAsync(old_pending,0,4,stream));
        reference_bounds_step<<<std::max(1u,blocks(rows)),128,0,stream>>>(z,old_boxes+1,old_cursors+1,work,old_pending);
        check(cudaGetLastError());
        int pending=0;
        check(cudaMemcpyAsync(&pending,old_pending,4,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
        ++tiles;expect(++rounds<=max_rounds,"reference bounds made no progress");
        if(!pending)break;
    }
    const size_t scratch_bytes=cugeo_geometry_cuda::preparation::region_bounds_scratch_bytes(z,false);
    void* scratch=nullptr;
    if(scratch_bytes)check(cudaMallocAsync(&scratch,scratch_bytes,stream));
    check(cugeo_geometry_cuda::preparation::region_bounds(scratch,z,new_boxes+1,nullptr,stream,[] { check(cudaGetLastError()); }));
    if(scratch)check(cudaFreeAsync(scratch,stream));
    check(cudaMemcpyAsync(previous.data(),old_boxes,(rows+2)*sizeof(Box),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(actual.data(),new_boxes,(rows+2)*sizeof(Box),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    expect(std::memcmp(previous.data(),actual.data(),actual.size()*sizeof(Box))==0,"bounds pass differs bitwise from the serial kernel");
    expect(std::memcmp(&actual.front(),&canary,sizeof(Box))==0 && std::memcmp(&actual.back(),&canary,sizeof(Box))==0,
           "bounds pass canary changed");
    for(uint64_t r=0;r<rows;++r) {
        for(auto i=begins[r];i<ends[r];++i) include(expected[r],coordinates[i*stride],coordinates[i*stride+1]);
        expect(equal(expected[r],actual[r+1]),"bounds differ from independent directed-rounding extrema");++rows_checked;
    }
    peak=std::max(peak,owner.physical_bytes());++cases;
}

void singleton(int64_t key,bool valid,cudaStream_t stream) {
    sx::DeviceArena owner;owner.reserve(layout_bytes({8,1,24,24,3}),2ull<<20,0);StreamDrain drain{stream};
    auto* input=owner.allocate<int64_t>(1);auto* validity=owner.allocate<uint8_t>(1);
    auto* codes=owner.allocate<uint64_t>(3);auto* keys=owner.allocate<int64_t>(3);auto* flags=owner.allocate<uint8_t>(3);
    // No write initializes a NULL input payload. Initcheck must observe that the
    // singleton kernel never reads it; zeroing it would hide that contract.
    const uint8_t bit=valid;
    if(valid)check(cudaMemcpyAsync(input,&key,8,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(validity,&bit,1,cudaMemcpyHostToDevice,stream));
    std::vector<uint64_t> code(3,UINT64_MAX);std::vector<int64_t> values(3,1234567);std::vector<uint8_t> bits(3,123);
    upload_array(codes,code,stream);upload_array(keys,values,stream);upload_array(flags,bits,stream);
    cugeo_geometry_cuda::geometry::ZonesView z{};z.rows=1;z.ids=input;z.id_valid=validity;
    cugeo_geometry_cuda::preparation::singleton_group<<<1,1,0,stream>>>(z,codes+1,keys+1,flags+1);check(cudaGetLastError());
    check(cudaMemcpyAsync(code.data(),codes,24,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(values.data(),keys,24,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(bits.data(),flags,3,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
    expect(code==std::vector<uint64_t>({UINT64_MAX,0,UINT64_MAX}),"singleton code or canary differs");
    expect(values==std::vector<int64_t>({1234567,valid ? key : 0,1234567}),"singleton key or NULL payload differs");
    expect(bits==std::vector<uint8_t>({123,bit,123}),"singleton validity or canary differs");++singletons;
}
}
int main() {
    try {
        check(cudaSetDevice(0));check(cudaFree(nullptr));local_check();
        for(bool nondefault:{false,true}) {
            proof::Stream stream(nondefault);
            for(unsigned stride:{2u,4u}) {
                for(uint64_t rows:{0,1,2,3,31,32,33,127,128,129,257,513}) proof::bounds(rows,0,129,stride,stream.value);
                for(uint64_t work:std::initializer_list<uint64_t>{1,31,32,33,127,128,129,16384,UINT64_MAX}) proof::bounds(3,257,work,stride,stream.value);
                for(uint64_t n:{16383,16384,16385,100000}) proof::bounds(1,n,16384,stride,stream.value);
            }
            for(int64_t key:{INT64_MIN,INT64_C(-1),INT64_C(0),INT64_C(7),INT64_MAX}) {
                proof::singleton(key,true,stream.value);proof::singleton(key,false,stream.value);
            }
        }
        { proof::Stream stream(true);proof::bounds(1,1000000,16384,2,stream.value); }
        proof::expect(proof::cases==101 && proof::singletons==20,"bounds/grouping proof domain incomplete");
        std::cout<<"{\"passed\":true,\"qualification\":false,\"cases\":"<<proof::cases<<",\"tiles\":"<<proof::tiles
                 <<",\"checked_rows\":"<<proof::rows_checked<<",\"singleton_cases\":"<<proof::singletons
                 <<",\"assertions\":"<<proof::checks<<",\"peak_device_bytes\":"<<proof::peak<<"}\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
