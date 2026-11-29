// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* On-demand exact small-block and CCCL trace-event controls. */
#include "physical_native/terrain/adapter.cu"
#include <fstream>
#include <limits>
#include <random>
int main(int argc, char **argv) {
  char error[1024]{};
  int code = boundary(error, sizeof(error), [&] {
    require(argc >= 2, "supply result JSON and optional --small-only/--negative");
    bool small_only = false, negative = false;
    for (int i = 2; i < argc; ++i) {
      std::string option(argv[i]);
      require(option == "--small-only" || option == "--negative", "unknown trace control option");
      small_only |= option == "--small-only";
      negative |= option == "--negative";
    }
    driver(cuInit(0)); CUdevice device; driver(cuDeviceGet(&device, 0));
    CUcontext context; driver(cuCtxCreate(&context, nullptr, 0, device));
    CUstream stream; driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    std::vector<size_t> sizes{0,1,2,31,32,33,127,255,256};
    if (!small_only) sizes.insert(sizes.end(),{257,513,2048});
    std::mt19937 random(1869); std::uniform_int_distribution<int> distribution(-2,3);
    std::ofstream report(argv[1]); require(report.good(), "trace report create");
    report << "{\"passed\":true,\"cases\":[";
    size_t cases = 0;
    for (size_t n : sizes) for (int pattern=0;pattern<4;++pattern) {
      std::vector<int> labels(std::max<size_t>(1,n),0);
      for (size_t i=0;i<n;++i) {
        labels[i]=pattern==0?0:pattern==1?int(i%2):pattern==2?-1:distribution(random);
        if (pattern==3 && i%3==0) labels[i]=std::numeric_limits<int>::min();
        if (pattern==3 && i%7==1) labels[i]=std::numeric_limits<int>::max();
      }
      std::vector<long long> expected;
      for (size_t i=0;i<n;++i) if (i==0 || labels[i]<0 || labels[i]!=labels[i-1]) expected.push_back(i);
      Storage storage(context,stream);
      int *simple=storage.upload(labels.data(),labels.size());
      long long *events=storage.allocate<long long>(std::max<size_t>(1,n));
      long long *count=storage.allocate<long long>(1); auto cuda_stream=reinterpret_cast<cudaStream_t>(stream);
      if (n<=256) {
        terrain_pack_events<<<1,256,0,cuda_stream>>>(n,simple,events,count);
        runtime(cudaGetLastError());
      } else {
        auto mask=storage.allocate<long long>(n),prefix=storage.allocate<long long>(n);
        event_mask<<<blocks(n),256,0,cuda_stream>>>(n,simple,mask);runtime(cudaGetLastError());
        size_t temporary_bytes=0;
        runtime(cub::DeviceScan::InclusiveSum(nullptr,temporary_bytes,mask,prefix,n,cuda_stream));
        auto temporary=storage.allocate<char>(temporary_bytes);
        runtime(cub::DeviceScan::InclusiveSum(temporary,temporary_bytes,mask,prefix,n,cuda_stream));
        pack_events<<<blocks(n,64),64,0,cuda_stream>>>(n,simple,prefix,events);runtime(cudaGetLastError());
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(count),reinterpret_cast<CUdeviceptr>(prefix+n-1),8,stream));
      }
      void *host=nullptr;driver(cuMemHostAlloc(&host,8*(n+1),0));
      driver(cuMemcpyDtoHAsync(host,reinterpret_cast<CUdeviceptr>(count),8,stream));
      if (!expected.empty()) driver(cuMemcpyDtoHAsync(static_cast<char *>(host)+8,reinterpret_cast<CUdeviceptr>(events),8*expected.size(),stream));
      storage.mark();storage.wait();
      auto values=static_cast<long long *>(host);require(values[0]==static_cast<long long>(expected.size()),"trace event count differs");
      if (negative && !expected.empty()) ++expected[0];
      for (size_t i=0;i<expected.size();++i) require(values[i+1]==expected[i],"trace event order differs");
      driver(cuMemFreeHost(host));
      if(cases++) report << ',';
      report << "{\"rays\":" << n << ",\"pattern\":" << pattern << ",\"events\":" << expected.size() << '}';
    }
    report << "],\"oracle\":\"Sequential input-run starts and every negative label, exact ordered indices\"}\n";
    report.close();require(report.good(),"trace report write");
    driver(cuStreamDestroy(stream));driver(cuCtxDestroy(context));
    std::printf("PASS native trace event ordering %zu cases\n",cases);
  });
  if(code) std::fprintf(stderr,"trace control status %d: %s\n",code,error);
  return code;
}
