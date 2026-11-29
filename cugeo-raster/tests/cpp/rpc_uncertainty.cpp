// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cmath>
#include <cugeo/raster/rpc.hpp>
#include <iostream>
#ifdef CUGEO_RASTER_TEST_RPC_UNCERTAINTY_CUDA
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif

int main() {
  std::array<double, 92> values{};
  values[0] = values[1] = -1.;
  for (std::size_t i = 7; i < 12; ++i)
    values[i] = 1.;
  values[14] = values[32] = values[53] = values[72] = 1.;
  const std::array<double, 6> correction{.25, 1.25, .125, -.5, -.25, .75};
  auto sensor = cugeo::raster::rpc_model::from_geotiff(values, &correction);
  cugeo_raster_rpc_uncertainty_options options{};
  options.abi_size = sizeof(options);
  options.observation_epoch = 2026.;
  options.step_metres = .125;
  const std::array<std::array<double, 3>, 1> points{{{6378137., 0., 0.}}};
  const std::array<std::array<double, 41>, 1> noise{};
  const std::array<std::uint8_t, 1> known{7};
  auto result = sensor.uncertainty_host(options, points, noise, known);
  sensor.close();
  assert((result.statuses[0] == std::array<std::uint32_t, 3>{0, 0, 0}));
  const auto &v = result.values[0];
  assert(v[0] == 0. && v[1] == .75);
  const double pi = std::acos(-1.), f = 1. / 298.257223563, e2 = f * (2. - f);
  const double east = 180. / (pi * 6378137.), north = 180. / (pi * 6378137. * (1. - e2));
  const std::array<double, 12> expected{0.,          .75 * east,   -.25 * north, 0.,
                                        .125 * east, 1.25 * north, .75 * east,   -.25 * north,
                                        0.,          .125 * east,  1.25 * north, 0.};
  for (std::size_t i = 0; i < expected.size(); ++i)
    assert(std::isfinite(v[2 + i]) && std::abs(v[2 + i] - expected[i]) < 1e-12);
  const std::array<double, 12> parameters{0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0.};
  for (std::size_t i = 0; i < parameters.size(); ++i)
    assert(v[14 + i] == parameters[i]);
  for (std::size_t i = 26; i < 37; ++i)
    assert(v[i] == 0.);
  std::cout << "RPC C++ owned host: complete payload and statuses passed\n";
#ifdef CUGEO_RASTER_TEST_RPC_UNCERTAINTY_CUDA
  assert(cudaFree(nullptr)==cudaSuccess);
  CUcontext primary=nullptr;
  assert(cuCtxGetCurrent(&primary)==CUDA_SUCCESS && primary);
  CUdevice device=0;assert(cuCtxGetDevice(&device)==CUDA_SUCCESS);
  cudaStream_t stream=nullptr;
  assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
  void *storage=nullptr,*flags=nullptr,*codes=nullptr;
  assert(cudaMalloc(&storage,83*sizeof(double))==cudaSuccess);
  assert(cudaMalloc(&flags,1)==cudaSuccess);
  assert(cudaMalloc(&codes,5*sizeof(std::uint32_t))==cudaSuccess);
  auto *p=static_cast<double*>(storage);
  auto *q=p+3;
  auto *output=p+44;
  std::array<double,83> staging{};staging[0]=6378137.;
  for(std::size_t i=44;i<83;++i) staging[i]=123.;
  std::array<std::uint32_t,5> row_status{77,77,77,77,77};
  assert(cudaMemcpyAsync(storage,staging.data(),sizeof(staging),cudaMemcpyHostToDevice,stream)==cudaSuccess);
  assert(cudaMemcpyAsync(flags,known.data(),1,cudaMemcpyHostToDevice,stream)==cudaSuccess);
  assert(cudaMemcpyAsync(codes,row_status.data(),sizeof(row_status),cudaMemcpyHostToDevice,stream)==cudaSuccess);
  auto device_sensor=cugeo::raster::rpc_model::from_geotiff(values,&correction);
  auto execution=device_sensor.enqueue_uncertainty(options,1,p,q,static_cast<std::uint8_t*>(flags),output+1,37,
      static_cast<std::uint32_t*>(codes)+1,3,reinterpret_cast<std::uintptr_t>(stream),64*1024*1024);
  device_sensor.close();
  CUcontext foreign=nullptr;
#if CUDA_VERSION >= 13000
  assert(cuCtxCreate(&foreign,nullptr,0,device)==CUDA_SUCCESS);
#else
  assert(cuCtxCreate(&foreign,0,device)==CUDA_SUCCESS);
#endif
  bool refused=false;
  try { execution.query(); } catch(const cugeo::raster::error &error) {
    refused=true;assert(error.code()==cugeo::raster::error_code::cuda_unavailable);
  }
  assert(refused);
  execution.close();
  CUcontext restored=nullptr;assert(cuCtxGetCurrent(&restored)==CUDA_SUCCESS && restored==foreign);
  assert(cuCtxSetCurrent(primary)==CUDA_SUCCESS);
  assert(cuCtxDestroy(foreign)==CUDA_SUCCESS);
  assert(cudaMemcpyAsync(staging.data(),storage,sizeof(staging),cudaMemcpyDeviceToHost,stream)==cudaSuccess);
  assert(cudaMemcpyAsync(row_status.data(),codes,sizeof(row_status),cudaMemcpyDeviceToHost,stream)==cudaSuccess);
  assert(cudaStreamSynchronize(stream)==cudaSuccess);
  assert((row_status==std::array<std::uint32_t,5>{77,0,0,0,77}));
  assert(staging[44]==123. && staging[82]==123.);
  assert(staging[45]==0. && staging[46]==.75);
  for(std::size_t i=0;i<expected.size();++i)assert(std::isfinite(staging[47+i]) && std::abs(staging[47+i]-expected[i])<1e-12);
  for(std::size_t i=0;i<parameters.size();++i)assert(staging[59+i]==parameters[i]);
  for(std::size_t i=71;i<82;++i)assert(staging[i]==0.);
  assert(cudaFree(codes)==cudaSuccess && cudaFree(flags)==cudaSuccess && cudaFree(storage)==cudaSuccess);
  assert(cudaStreamDestroy(stream)==cudaSuccess);
  std::cout<<"RPC C++ owned CUDA: complete payload, canaries, early sensor close and context restore passed\n";
#endif
}
