// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include CUGEO_GEOMETRY_CUDA_PREPARATION_QUERY_SOURCE
#include <array>
#include <iostream>
#include <vector>

namespace proof {
uint64_t cases=0;
void expect(bool value,const char* why) {
    if (!value) throw std::runtime_error(why);
}
struct Stream {
    cudaStream_t value=nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};
struct Memory {
    std::vector<void*> blocks;
    ~Memory() { for (auto* p:blocks) cudaFree(p); }
    template<class T> T* copy(const std::vector<T>& values) {
        T* p=nullptr;
        check(cudaMalloc(&p,values.size()*sizeof(T)));
        blocks.push_back(p);
        check(cudaMemcpy(p,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice));
        // Pageable uploads may return before the device write; consumers use a non-blocking stream.
        check(cudaStreamSynchronize(nullptr));
        return p;
    }
};
__global__ void seeded_add(unsigned long long* counts,int* errors,int* accepted) {
    const unsigned i=threadIdx.x;
    const uint64_t amounts[]={0,1,2,1,0,UINT64_MAX};
    if (i<6) accepted[i]=count_add(counts+i,amounts[i],errors+i);
}
void checked_add(cudaStream_t stream) {
    Memory m;
    const auto cap=uint64_t(INT64_MAX);
    auto* counts=m.copy(std::vector<unsigned long long>{cap,cap-1,cap-1,cap,0,0});
    auto* errors=m.copy(std::vector<int>(6));
    auto* accepted=m.copy(std::vector<int>(6));
    seeded_add<<<1,32,0,stream>>>(counts,errors,accepted);
    check(cudaGetLastError());
    std::array<unsigned long long,6> actual{};
    std::array<int,6> status{},ok{};
    check(cudaMemcpyAsync(actual.data(),counts,sizeof(actual),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(status.data(),errors,sizeof(status),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(ok.data(),accepted,sizeof(ok),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    expect(actual==std::array<unsigned long long,6>{cap,cap,cap-1,cap,0,0},"checked add changed a rejected counter");
    expect(status==std::array<int,6>{0,0,2,2,0,2},"checked add capacity classification");
    expect(ok==std::array<int,6>{1,1,0,0,1,0},"checked add acceptance");
    ++cases;
}
struct Result {
    uint64_t count;
    std::array<unsigned long long,3> metrics;
    int error;
};
void describe(const char* label,bool bounded,uint64_t initial,uint64_t tile,uint64_t work,const Result& result) {
    std::cerr<<label<<" bounded="<<bounded<<" initial="<<initial<<" tile="<<tile<<" work="<<work
             <<" count="<<result.count<<" error="<<result.error
             <<" metrics=["<<result.metrics[0]<<','<<result.metrics[1]<<','<<result.metrics[2]<<"]\n";
}
// Every point is the centre of the one square. The independent count and
// candidate/match totals are the number of points, independent of scheduling.
Result execute(bool bounded,uint64_t initial,uint64_t tile,uint64_t work,cudaStream_t stream) {
    constexpr uint64_t n=259;
    Memory m;
    cugeo_geometry_cuda_rt_points points{};
    points.rows=n;points.coordinates=m.copy(std::vector<double>(4*n,0));
    points.states=m.copy(std::vector<uint8_t>(n,2));
    points.dimensions=m.copy(std::vector<uint8_t>(n,0));
    cugeo_geometry_cuda_rt_zones z{};z.rows=z.parts=z.rings=1;z.vertices=5;
    z.coordinates=m.copy(std::vector<double>{-1,-1,0,0,1,-1,0,0,1,1,0,0,-1,1,0,0,-1,-1,0,0});
    z.row_parts=m.copy(std::vector<uint64_t>{0,1});
    z.part_rings=m.copy(std::vector<uint64_t>{0,1});
    z.ring_coordinates=m.copy(std::vector<uint64_t>{0,5});
    z.states=m.copy(std::vector<uint8_t>{2});z.dimensions=m.copy(std::vector<uint8_t>{0});
    z.families=m.copy(std::vector<uint8_t>{3});
    const auto* tree=m.copy(std::vector<Box>(1));
    const auto* bounds=m.copy(std::vector<Box>{{-1,-1,1,1}});
    const auto* order=m.copy(std::vector<uint64_t>{0});
    const auto* codes=m.copy(std::vector<uint64_t>{0});
    auto* counts=m.copy(std::vector<unsigned long long>{initial});
    auto* metrics=m.copy(std::vector<unsigned long long>(3));
    auto* error=m.copy(std::vector<int>{0});auto* pending=m.copy(std::vector<int>{0});
    auto* states=m.copy(std::vector<PointState>(tile));
    const cugeo_geometry_cuda::geometry::PointRegionYDirectory directory{};
    for (uint64_t base=0;base<n;base+=tile) {
        auto batch=points;
        batch.rows=std::min(tile,n-base);batch.coordinates+=4*base;
        batch.states+=base;batch.dimensions+=base;
        start_points<<<blocks(batch.rows),128,0,stream>>>(batch,states);
        check(cudaGetLastError());
        int more=1;unsigned rounds=0;
        while (more) {
            check(cudaMemsetAsync(pending,0,sizeof(int),stream));
            match_step<<<blocks(batch.rows),128,0,stream>>>(batch,region_view(z),tree,bounds,order,1,
                codes,nullptr,directory,states,work,counts,metrics,pending,error,bounded);
            check(cudaGetLastError());
            check(cudaMemcpyAsync(&more,pending,sizeof(int),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            expect(++rounds<100,"count continuation stalled");
            if (work==1 && rounds==1) expect(more==1,"small work budget skipped continuation");
        }
    }
    Result result{};
    check(cudaMemcpyAsync(&result.count,counts,sizeof(result.count),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(result.metrics.data(),metrics,sizeof(result.metrics),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(&result.error,error,sizeof(result.error),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    ++cases;
    return result;
}
void run() {
    Stream stream;
    checked_add(stream.value);
    const auto reference=execute(false,0,259,4096,stream.value);
    if (!(reference.count==259 && !reference.error && reference.metrics[0]==259 && reference.metrics[1]==259))
        describe("reference",false,0,259,4096,reference);
    expect(reference.count==259 && !reference.error && reference.metrics[0]==259 && reference.metrics[1]==259,
           "square-centre count oracle");
    for (const auto tile:{1,31,33,64,127,128,129,137,259})
        for (const auto work:{1,19,4096})
            for (const bool bounded:{false,true}) {
                const auto result=execute(bounded,0,tile,work,stream.value);
                if (!(result.count==reference.count && !result.error && result.metrics==reference.metrics)) {
                    describe("actual",bounded,0,tile,work,result);
                    describe("expected",bounded,0,tile,work,reference);
                }
                expect(result.count==reference.count && !result.error && result.metrics==reference.metrics,
                       "bounded/checked tile continuation counts or telemetry differ");
            }
    for (const auto remaining:{0,1}) {
        const auto result=execute(false,uint64_t(INT64_MAX)-remaining,33,1,stream.value);
        if (!(result.count==uint64_t(INT64_MAX) && result.error==2 && result.metrics[1]==uint64_t(remaining))) {
            describe("actual",false,uint64_t(INT64_MAX)-remaining,33,1,result);
            describe("expected",false,uint64_t(INT64_MAX)-remaining,33,1,
                     Result{uint64_t(INT64_MAX),{259,uint64_t(remaining),0},2});
        }
        expect(result.count==uint64_t(INT64_MAX) && result.error==2 && result.metrics[1]==uint64_t(remaining),
               "failed count advanced matched telemetry or wrapped");
    }
}
}
int main() {
    try {
        proof::run();
        std::cout<<"{\"passed\":true,\"synthetic_arithmetic_cases\":"<<proof::cases<<"}\n";
        return 0;
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n';return 1; }
}
