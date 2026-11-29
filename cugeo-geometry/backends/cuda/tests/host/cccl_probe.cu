// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Compile and execute the supported CCCL >=3.3,<4 API. This is no spatial performance claim.
#include <cub/version.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/version.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cuda/std/type_traits>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <limits>
static_assert(CUB_VERSION >= 300300 && CUB_VERSION < 400000,
              "probe requires CUB from CCCL >=3.3,<4");
static_assert(THRUST_VERSION >= 300300 && THRUST_VERSION < 400000,
              "probe requires Thrust from CCCL >=3.3,<4");
static_assert(cuda::std::is_same<uint64_t,uint64_t>::value, "libcu++ available");
struct twice { __host__ __device__ uint64_t operator()(uint64_t x) const { return 2*x; } };
#define CHECK(call) do { const auto e=(call); if(e!=cudaSuccess) { std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); return 1; } } while(0)
int main() {
    cudaStream_t stream{}; CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    constexpr uint64_t n=5;
    const uint64_t keys[n]={UINT64_MAX,0,7,0,1}, ids[n]={0,1,2,3,4};
    uint64_t *kin,*kout,*vin,*vout,*scan;
    CHECK(cudaMalloc(&kin,n*8)); CHECK(cudaMalloc(&kout,n*8));
    CHECK(cudaMalloc(&vin,n*8)); CHECK(cudaMalloc(&vout,n*8)); CHECK(cudaMalloc(&scan,n*8));
    CHECK(cudaMemcpyAsync(kin,keys,n*8,cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(vin,ids,n*8,cudaMemcpyHostToDevice,stream));
    size_t sort_bytes=0,scan_bytes=0;
    CHECK(cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,kin,kout,vin,vout,n,0,64,stream));
    auto virtual_values=thrust::make_transform_iterator(thrust::make_counting_iterator(uint64_t(0)),twice{});
    CHECK(cub::DeviceScan::ExclusiveSum(nullptr,scan_bytes,virtual_values,scan,int64_t(n),stream));
    void* scratch{}; const size_t bytes=sort_bytes>scan_bytes?sort_bytes:scan_bytes;
    CHECK(cudaMalloc(&scratch,bytes));
    CHECK(cub::DeviceRadixSort::SortPairs(scratch,sort_bytes,kin,kout,vin,vout,n,0,64,stream));
    CHECK(cub::DeviceScan::ExclusiveSum(scratch,scan_bytes,virtual_values,scan,int64_t(n),stream));
    uint64_t sorted[n],order[n],sums[n];
    CHECK(cudaMemcpyAsync(sorted,kout,n*8,cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(order,vout,n*8,cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(sums,scan,n*8,cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    const uint64_t expected[n]={0,0,1,7,UINT64_MAX}, expected_order[n]={1,3,4,2,0}, expected_sums[n]={0,0,2,6,12};
    for(unsigned i=0;i<n;++i) if(sorted[i]!=expected[i]||order[i]!=expected_order[i]||sums[i]!=expected_sums[i]) return 2;
    std::printf("CCCL >=3.3,<4 (CUB %d, Thrust %d) sort/scan int64 extents; explicit stream; caller scratch %zu bytes; stable duplicate keys; composed Thrust iterator: PASS\n",CUB_VERSION,THRUST_VERSION,bytes);
    CHECK(cudaFree(scratch)); CHECK(cudaFree(kin)); CHECK(cudaFree(kout)); CHECK(cudaFree(vin)); CHECK(cudaFree(vout)); CHECK(cudaFree(scan)); CHECK(cudaStreamDestroy(stream));
}
