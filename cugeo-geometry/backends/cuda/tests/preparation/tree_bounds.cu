// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include CUGEO_GEOMETRY_CUDA_PREPARATION_QUERY_SOURCE
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace proof {
uint64_t cases=0,checks=0,checked_nodes=0,checked_order=0,peak=0;
void expect(bool value,const char* why) { ++checks; if (!value) throw std::runtime_error(why); }
struct Stream {
    cudaStream_t value=nullptr;
    explicit Stream(bool create) { if (create) check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
};
struct DrainStream { cudaStream_t stream; ~DrainStream() { cudaStreamSynchronize(stream); } };

__global__ void dense_leaves(const Box* bounds,const uint64_t* order,uint64_t n,Box* tree) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x)
        tree[n+i]=order[i]==UINT64_MAX ? empty_box() : bounds[order[i]];
}
__global__ void dense_parents(Box* tree,uint64_t base) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<base;i+=uint64_t(gridDim.x)*blockDim.x)
        tree[base+i]=merge(tree[2*(base+i)],tree[2*(base+i)+1]);
}
__global__ void materialize(const Box* tree,const Box* bounds,const uint64_t* order,uint64_t n,Box* output) {
    for (uint64_t node=1+uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;node<2*n;node+=uint64_t(gridDim.x)*blockDim.x)
        output[node-1]=cugeo_geometry_cuda::geometry::tree_box(tree,bounds,order,n,node);
}
__global__ void trace_complete_tree(uint64_t leaves,uint64_t* output) {
    uint64_t node=1,index=0;
    while (node) {
        output[index++]=node;
        node=node<leaves ? node*2 : cugeo_geometry_cuda::geometry::next_node(node);
    }
    output[index]=0;
}
void verify_complete_tree_traversal(cudaStream_t stream) {
    const std::vector<uint64_t> expected{1,2,4,5,3,6,7,0};
    std::vector<uint64_t> actual(expected.size());
    sx::DeviceArena owner;
    owner.reserve(expected.size()*sizeof(uint64_t),128ull<<20,0);
    auto* output=owner.allocate<uint64_t>(expected.size());
    trace_complete_tree<<<1,1,0,stream>>>(4,output); check(cudaGetLastError());
    check(cudaMemcpyAsync(actual.data(),output,actual.size()*sizeof(uint64_t),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    expect(actual==expected,"complete-tree DFS successor changed root/left/right/leaf/end traversal");
}
void run(uint64_t rows,unsigned permutation,cudaStream_t stream) {
    const auto n=power2(std::max<uint64_t>(rows,1));
    std::vector<Box> bounds(rows),expected(2*n-1),actual(2*n-1);
    std::vector<uint64_t> order(n,UINT64_MAX),observed_order(n);
    const auto inf=std::numeric_limits<float>::infinity(),tiny=std::numeric_limits<float>::denorm_min();
    for (uint64_t i=0;i<rows;++i) {
        bounds[i]={-float(i%1024+1),float(i%31),float(i%1024+1),float(i%31+1)};
        if (i%11==0) bounds[i]={inf,inf,-inf,-inf};
        else if (i%13==0) bounds[i]={-FLT_MAX,-FLT_MAX,FLT_MAX,FLT_MAX};
        else if (i%17==0) bounds[i]={-0.0f,-0.0f,0.0f,0.0f};
        else if (i%19==0) bounds[i]={-tiny,-tiny,tiny,tiny};
        order[i]=permutation==0 ? i : permutation==1 ? rows-i-1 : (i+rows/3)%rows;
    }
    sx::DeviceArena owner;
    owner.reserve(layout_bytes({rows*sizeof(Box),(n+2)*sizeof(Box),2*n*sizeof(Box),n*8,n*8,(2*n-1)*sizeof(Box)}),128ull<<20,0);
    DrainStream drain{stream};
    auto* b=owner.allocate<Box>(rows); auto* guarded=owner.allocate<Box>(n+2); auto* tree=guarded+1;
    auto* dense=owner.allocate<Box>(2*n); auto* indices=owner.allocate<uint64_t>(n);
    auto* reference_order=owner.allocate<uint64_t>(n); auto* output=owner.allocate<Box>(2*n-1);
    const Box canary{123.5f,-17.0f,2.0f,3.0f}; Box guards[2]{};
    if (rows) {
        check(cudaMemcpyAsync(b,bounds.data(),rows*sizeof(Box),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(indices,order.data(),rows*8,cudaMemcpyHostToDevice,stream));
    }
    check(cudaMemcpyAsync(reference_order,order.data(),n*8,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(guarded,&canary,sizeof(Box),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(guarded+n+1,&canary,sizeof(Box),cudaMemcpyHostToDevice,stream));
    if (rows<n) { pad_order<<<blocks(n-rows),128,0,stream>>>(indices,rows,n); check(cudaGetLastError()); }
    dense_leaves<<<blocks(n),128,0,stream>>>(b,reference_order,n,dense); check(cudaGetLastError());
    for (auto base=n/2;base;base/=2) {
        parents<<<blocks(base),128,0,stream>>>(tree,b,indices,n,base); check(cudaGetLastError());
        dense_parents<<<blocks(base),128,0,stream>>>(dense,base); check(cudaGetLastError());
    }
    materialize<<<blocks(2*n-1),128,0,stream>>>(tree,b,indices,n,output); check(cudaGetLastError());
    check(cudaMemcpyAsync(expected.data(),dense+1,(2*n-1)*sizeof(Box),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(actual.data(),output,(2*n-1)*sizeof(Box),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(observed_order.data(),indices,n*8,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(guards,guarded,sizeof(Box),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(guards+1,guarded+n+1,sizeof(Box),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    for (uint64_t i=0;i<actual.size();++i) {
        expect(std::memcmp(&actual[i],&expected[i],sizeof(Box))==0,"implicit leaf or internal bound differs from dense tree"); ++checked_nodes;
    }
    for (uint64_t i=0;i<n;++i) { expect(observed_order[i]==order[i],"permutation or padded sentinel differs"); ++checked_order; }
    for (const auto& guard:guards) expect(std::memcmp(&guard,&canary,sizeof(Box))==0,"compact tree extent overwritten");
    peak=std::max(peak,owner.physical_bytes()); expect(peak<=128ull<<20,"private tree proof exceeds device budget"); ++cases;
}
}
int main() {
    try {
        check(cudaSetDevice(0)); check(cudaFree(nullptr));
        for (bool nondefault:{false,true}) {
            proof::Stream stream(nondefault);
            proof::verify_complete_tree_traversal(stream.value);
            for (uint64_t rows:{0,1,2,3,7,8,9,127,128,129,65535,65536,65537,1000000})
                for (unsigned permutation=0;permutation<3;++permutation) proof::run(rows,permutation,stream.value);
        }
        proof::expect(proof::cases==84,"tree proof domain incomplete");
        std::cout<<"{\"passed\":true,\"qualification\":false,\"cases\":"<<proof::cases
            <<",\"checked_nodes\":"<<proof::checked_nodes<<",\"checked_order\":"<<proof::checked_order
            <<",\"assertions\":"<<proof::checks<<",\"peak_device_bytes\":"<<proof::peak<<"}\n";
        return 0;
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
