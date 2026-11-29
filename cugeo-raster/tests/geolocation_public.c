// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* On-demand installed C11/C++20 consumers with input-derived exact pixels. */
#include <cugeo/raster/raster.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef __cplusplus
#include <cugeo/raster/geolocation.hpp>
#define ZERO {}
#else
#define ZERO {0}
#endif
#define GPU(call) do { if ((call) != 0) { fprintf(stderr,"CUDA call failed at line %d\n",__LINE__); return 1; } } while (0)
#define API(call) do { if ((call) != CUGEO_RASTER_SUCCESS) { fprintf(stderr,"raster call failed at line %d: %s\n",__LINE__,error.message); return 1; } } while (0)

int main(void) {
  GPU(cudaFree(NULL));
  CUcontext context = NULL;
  GPU(cuCtxGetCurrent(&context));
  cudaStream_t explicit_stream = NULL;
  GPU(cudaStreamCreateWithFlags(&explicit_stream, cudaStreamNonBlocking));
  const uintptr_t streams[] = {0,1,2,(uintptr_t)explicit_stream};
  const float x[] = {0,1,0,1};
  const double y[] = {0,0,1,1};
  const float values[] = {3,5,7,11};
  float *source = NULL, *destination = NULL;
  unsigned char *status = NULL;
  GPU(cudaMalloc((void **)&source,sizeof(values)));
  GPU(cudaMalloc((void **)&destination,8*sizeof(float)));
  GPU(cudaMalloc((void **)&status,4));
  size_t compared = 0;
  for (size_t selected = 0; selected < sizeof(streams)/sizeof(streams[0]); ++selected) {
    const uintptr_t stream = streams[selected];
    for (uint32_t form = 0; form <= 2; form += 2) {
      const uint32_t methods[] = {CUGEO_RASTER_NEAREST,CUGEO_RASTER_BILINEAR};
      for (size_t method = 0; method < sizeof(methods)/sizeof(methods[0]); ++method) {
        const uint32_t interpolation = methods[method];
        cugeo_raster_error error = ZERO; error.abi_size = sizeof(error);
        cugeo_raster_geolocation_options options = ZERO;
        options.abi_size = sizeof(options); options.form = form;
        options.source_width = 2; options.source_height = 2;
        options.x.abi_size = sizeof(options.x); options.x.dtype = 0;
        options.x.residency = CUGEO_RASTER_RESIDENCY_HOST;
        options.x.data = x; options.x.extent_bytes = sizeof(x);
        options.x.width = 2; options.x.height = 2;
        options.x.row_stride_bytes = 2*sizeof(float); options.x.column_stride_bytes = sizeof(float);
        options.y = options.x; options.y.dtype = 1;
        options.y.data = y; options.y.extent_bytes = sizeof(y);
        options.y.row_stride_bytes = 2*sizeof(double); options.y.column_stride_bytes = sizeof(double);
        options.crs = "EPSG:4326";
        if (form == 0) { options.steps[0] = 1; options.steps[1] = 1; }
        cugeo_raster_geolocation_plan_options plan_options = ZERO;
        plan_options.abi_size = sizeof(plan_options);
        plan_options.dtype = CUGEO_RASTER_FLOAT32; plan_options.bands = 1;
        plan_options.destination.abi_size = sizeof(plan_options.destination);
        plan_options.destination.width = 2; plan_options.destination.height = 2;
        plan_options.destination.transform[0] = .25; plan_options.destination.transform[3] = .25;
        plan_options.destination.transform[1] = 1; plan_options.destination.transform[5] = 1;
        const int suggest = selected == 0 && form == 0 && method == 0;
        cugeo_raster_grid suggested = ZERO; suggested.abi_size = sizeof(suggested);
        cugeo_raster_geolocation_planning_receipt planning = ZERO; planning.abi_size = sizeof(planning);
        plan_options.destination_crs = options.crs; plan_options.interpolation = interpolation;
        plan_options.nodata_policy = CUGEO_RASTER_NODATA_ALL_BANDS;
        float initial[8]; for (size_t n=0;n<8;++n) initial[n]=197;
        GPU(cudaMemcpyAsync(source,values,sizeof(values),cudaMemcpyHostToDevice,(cudaStream_t)stream));
        GPU(cudaMemcpyAsync(destination,initial,sizeof(initial),cudaMemcpyHostToDevice,(cudaStream_t)stream));
        cugeo_raster_warp_io io = ZERO; io.abi_size = sizeof(io);
        io.source.abi_size = sizeof(io.source); io.source.dtype = CUGEO_RASTER_FLOAT32;
        io.source.data = source; io.source.extent_bytes = sizeof(values);
        io.source.width = 2; io.source.height = 2; io.source.bands = 1;
        io.source.row_stride_bytes = 2*sizeof(float); io.source.pixel_stride_bytes = sizeof(float); io.source.band_stride_bytes = sizeof(float);
        io.destination = io.source; io.destination.data = destination+1;
        io.destination.row_stride_bytes = 3*sizeof(float); io.destination.extent_bytes = 5*sizeof(float);
        io.status = status; io.status_bytes = 4;
        cugeo_raster_geolocation_planning_options planning_options = ZERO;
        planning_options.abi_size = sizeof(planning_options);
#ifdef __cplusplus
        using namespace cugeo::raster;
        auto grid = form == 2 ? geolocation_grid::from_pair(options.x,options.y,2,2,options.crs) : geolocation_grid::create(options);
        if (grid.metadata().empty()) return 2;
        if (suggest) suggested = grid.suggested_output(options.crs,
            cuda_context_ref((uintptr_t)context),cuda_stream_ref(stream),{},planning_options,{},&planning);
        auto plan = grid.plan(plan_options);
        grid.close();
        auto prepared = plan.prepare(cuda_context_ref((uintptr_t)context),cuda_stream_ref(stream),4);
        if (prepared.memory().empty()) return 3;
        plan.close();
        auto execution = prepared.enqueue(io,cuda_stream_ref(stream));
        prepared.close(); execution.wait();
        const auto receipt = execution.receipt();
        if (receipt.output_bytes != sizeof(values)) return 4;
        execution.close();
#else
        cugeo_raster_geolocation_grid *grid = NULL;
        cugeo_raster_geolocation_plan *plan = NULL;
        cugeo_raster_geolocation_prepared *prepared = NULL;
        cugeo_raster_geolocation_execution *execution = NULL;
        API(cugeo_raster_geolocation_grid_create(&options,&grid,NULL,&error));
        if (suggest) {
          cugeo_raster_grid_override request = ZERO; request.abi_size = sizeof(request);
          API(cugeo_raster_geolocation_grid_suggested_output(grid,options.crs,&request,
              (uintptr_t)context,stream,&planning_options,NULL,0,&suggested,&planning,&error));
        }
        API(cugeo_raster_geolocation_plan_create(grid,&plan_options,&plan,NULL,&error));
        API(cugeo_raster_geolocation_grid_close(&grid,&error));
        API(cugeo_raster_geolocation_prepare_cuda(plan,(uintptr_t)context,4,0,stream,&prepared,&error));
        API(cugeo_raster_geolocation_plan_close(&plan,&error));
        API(cugeo_raster_geolocation_enqueue_cuda(prepared,&io,stream,NULL,0,&execution,&error));
        API(cugeo_raster_geolocation_prepared_close(&prepared,&error));
        API(cugeo_raster_geolocation_execution_wait(execution,&error));
        cugeo_raster_compute_receipt_v1 receipt = ZERO; receipt.abi_size = sizeof(receipt);
        API(cugeo_raster_geolocation_execution_receipt(execution,&receipt,&error));
        if (receipt.output_bytes != sizeof(values)) return 4;
        API(cugeo_raster_geolocation_execution_close(&execution,&error));
#endif
        float result[8]; unsigned char flags[4];
        GPU(cudaMemcpyAsync(result,destination,sizeof(result),cudaMemcpyDeviceToHost,(cudaStream_t)stream));
        GPU(cudaMemcpyAsync(flags,status,sizeof(flags),cudaMemcpyDeviceToHost,(cudaStream_t)stream));
        GPU(cudaStreamSynchronize((cudaStream_t)stream));
        const float nearest[] = {197,3,5,197,7,11,197,197};
        const float bilinear[] = {197,4.625f,6.5f,197,8,11,197,197};
        const float *expected = interpolation == CUGEO_RASTER_BILINEAR ? bilinear : nearest;
        if (suggest) {
          const double reference[] = {0,1,0,2,0,-1};
          if (suggested.width != 2 || suggested.height != 2 || !planning.kernel_launches || !planning.allocated_bytes) return 8;
          for (size_t n=0;n<6;++n) if (!isfinite(suggested.transform[n]) || fabs(suggested.transform[n]-reference[n])>1e-12) return 9;
          puts("Public native planning: independent GDAL 3.8.4 2x2 grid and actual receipt");
        }
        for (size_t n=0;n<8;++n) if (result[n] != expected[n]) {
          fprintf(stderr,"pixel/guard %zu: %g != %g\n",n,(double)result[n],(double)expected[n]);return 5;
        }
        for (size_t n=0;n<4;++n) if (flags[n] != 0) return 6;
        compared += sizeof(values)/sizeof(values[0]);
      }
    }
  }
  GPU(cudaFree(source)); GPU(cudaFree(destination)); GPU(cudaFree(status));
  GPU(cudaStreamDestroy(explicit_stream));
  if (compared == 0) return 7;
  printf("Public native consumer: %zu exact image values plus all guards/statuses\n",compared);
  return 0;
}
