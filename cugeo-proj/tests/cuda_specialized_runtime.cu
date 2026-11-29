// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/proj.h"
#include "support/cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using cugeo_proj_test::check;
using cugeo_proj_test::check_cuda;
using cugeo_proj_test::contiguous;
using cugeo_proj_test::contiguous_status;

constexpr size_t kRows = 3;
constexpr double kLongitude[kRows] = {14.42, 12.09, 22.56};
constexpr double kLatitude[kRows] = {50.08, 47.73, 51.06};

// Independent PROJ always_xy results for EPSG:4156 -> EPSG:5514.
constexpr double kNorthX[kRows] = {
    -743101.0138945349,
    -951555.9378801632,
    -159523.53474957866,
};
constexpr double kNorthY[kRows] = {
    -1043898.6603558618,
    -1276319.151569745,
    -983087.5480082368,
};

// EPSG:5513 exposes southing, westing: (-northing, -easting).
constexpr double kRegularX[kRows] = {
    1043898.6603558618,
    1276319.151569745,
    983087.5480082368,
};
constexpr double kRegularY[kRows] = {
    743101.0138945349,
    951555.9378801632,
    159523.53474957866,
};

// Independent PROJ 9.4 always_xy anchors near the visible-disk limb. These
// rows exposed micrometre-scale inverse drift in an algebraically equivalent
// unit-vector formulation, for both geostationary sweep conventions.
constexpr double kGeosXLongitude[kRows] = {
    -64.17468629888997,
    -34.67984926786239,
    71.89269899663027,
};
constexpr double kGeosXLatitude[kRows] = {
    60.36436267176896,
    -74.383845164138,
    -18.914033124921446,
};
constexpr double kGeosXX[kRows] = {
    -2470644.445362249,
    -850930.7320921834,
    5055340.7179116495,
};
constexpr double kGeosXY[kRows] = {
    4814529.521805233,
    -5335418.292324915,
    -1823196.4222834227,
};

constexpr double kGeosYLongitude[kRows] = {
    68.09480071867524,
    -40.54267065855467,
    46.60105100264074,
};
constexpr double kGeosYLatitude[kRows] = {
    -54.71999207368408,
    73.06319922201672,
    -64.72973076709664,
};
constexpr double kGeosYX[kRows] = {
    2998493.000579519,
    -1063646.0193653996,
    1760646.1584414411,
};
constexpr double kGeosYY[kRows] = {
    -4507962.286770525,
    5297628.691364718,
    -5062684.94497337,
};

constexpr double kGeosRejectedX[kRows] = {
    -1551320.165452142,
    -432486.66841000837,
    1148743.549988516,
};
constexpr double kGeosRejectedY[kRows] = {
    -5192450.239278316,
    -5399127.72027923,
    5294039.574408359,
};

constexpr double kGeosBoundaryX[kRows] = {
    0.0,
    5422198.845047398,
    5422198.8450473985,
};
constexpr double kGeosBoundaryY[kRows] = {0.0, 0.0, 0.0};
constexpr double kGeosBoundaryLongitude[kRows] = {
    0.0,
    77.52823810154487,
    0.0,
};
constexpr double kGeosBoundaryLatitude[kRows] = {0.0, 0.0, 0.0};
constexpr uint8_t kGeosBoundaryStatus[kRows] = {
    CUGEO_PROJ_ROW_OK,
    CUGEO_PROJ_ROW_OK,
    CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
};
constexpr uint8_t kGeosRejectedStatus[kRows] = {
    CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
    CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
    CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
};

constexpr const char* kGeographicWgs84 = "EPSG:4326";
constexpr const char* kGeosSweepX =
    "+proj=geos +lon_0=0 +h=35785831 +sweep=x +x_0=0 +y_0=0 "
    "+datum=WGS84 +units=m +type=crs";
constexpr const char* kGeosSweepY =
    "+proj=geos +lon_0=0 +h=35785831 +sweep=y +x_0=0 +y_0=0 "
    "+datum=WGS84 +units=m +type=crs";

void run_direction(uint32_t source, uint32_t target, const double* input_x,
                   const double* input_y, const double* expected_x,
                   const double* expected_y, bool inverse, CUcontext context,
                   cudaStream_t stream, const char* source_crs = nullptr,
                   const char* target_crs = nullptr,
                   const uint8_t* expected_statuses = nullptr) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan = nullptr;
  if (source_crs != nullptr && target_crs != nullptr) {
    cugeo_proj_crs_plan_options options{sizeof(cugeo_proj_crs_plan_options),
                                     source_crs, target_crs, 2, 1, 0, 0, 0};
    check(cugeo_proj_plan_create_crs(&options, 0, 0, nullptr,  &plan, &error), error,
          "CRS plan create");
  } else {
    cugeo_proj_plan_options options{sizeof(cugeo_proj_plan_options), source, target,
                                 2, 1, 0, 0, 0};
    check(cugeo_proj_plan_create(&options, 0, 0, nullptr,  &plan, &error), error, "plan create");
  }

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                             &prepared, &error),
        error, "prepare");
  check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr,  &workspace, &error), error,
        "workspace create");

  double* device_x = nullptr;
  double* device_y = nullptr;
  double* device_out_x = nullptr;
  double* device_out_y = nullptr;
  uint8_t* device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, sizeof(double) * kRows), "cudaMalloc x");
  check_cuda(cudaMalloc(&device_y, sizeof(double) * kRows), "cudaMalloc y");
  check_cuda(cudaMalloc(&device_status, kRows), "cudaMalloc status");
  check_cuda(cudaMemcpyAsync(device_x, input_x, sizeof(double) * kRows,
                             cudaMemcpyHostToDevice, stream),
             "copy x");
  check_cuda(cudaMemcpyAsync(device_y, input_y, sizeof(double) * kRows,
                             cudaMemcpyHostToDevice, stream),
             "copy y");

  // Exercise exact in-place execution for inverse; forward uses distinct
  // outputs so both supported alias modes execute for both Krovak variants.
  if (inverse) {
    device_out_x = device_x;
    device_out_y = device_y;
  } else {
    check_cuda(cudaMalloc(&device_out_x, sizeof(double) * kRows),
               "cudaMalloc out x");
    check_cuda(cudaMalloc(&device_out_y, sizeof(double) * kRows),
               "cudaMalloc out y");
  }

  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(cugeo_proj_transform_io);
  io.x = contiguous(device_x, kRows);
  io.y = contiguous(device_y, kRows);
  io.out_x = contiguous(device_out_x, kRows);
  io.out_y = contiguous(device_out_y, kRows);
  io.status = contiguous_status(device_status, kRows);

  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        &error),
        error, "enqueue");
  check(cugeo_proj_execution_wait(execution, &error), error, "execution wait");
  cugeo_proj_execution_release(execution);

  double output_x[kRows];
  double output_y[kRows];
  uint8_t output_status[kRows];
  check_cuda(cudaMemcpy(output_x, device_out_x, sizeof(output_x),
                        cudaMemcpyDeviceToHost),
             "read x");
  check_cuda(cudaMemcpy(output_y, device_out_y, sizeof(output_y),
                        cudaMemcpyDeviceToHost),
             "read y");
  check_cuda(cudaMemcpy(output_status, device_status, sizeof(output_status),
                        cudaMemcpyDeviceToHost),
             "read status");

  for (size_t row = 0; row < kRows; ++row) {
    const uint8_t expected_status =
        expected_statuses == nullptr ? CUGEO_PROJ_ROW_OK : expected_statuses[row];
    if (expected_status != CUGEO_PROJ_ROW_OK) {
      if (output_status[row] != expected_status ||
          !std::isnan(output_x[row]) || !std::isnan(output_y[row])) {
        std::fprintf(stderr,
                     "rejected row %zu expected status %u, returned %u and "
                     "outputs %.17g %.17g\n", row,
                     static_cast<unsigned>(expected_status),
                     static_cast<unsigned>(output_status[row]), output_x[row],
                     output_y[row]);
        std::exit(5);
      }
      continue;
    }
    if (output_status[row] != CUGEO_PROJ_ROW_OK) {
      std::fprintf(stderr, "EPSG:%u -> EPSG:%u row %zu status %u\n", source,
                   target, row, static_cast<unsigned>(output_status[row]));
      std::exit(2);
    }
    double error_metres;
    if (inverse) {
      const double latitude_radians =
          expected_y[row] * 3.141592653589793238462643383279502884 / 180.0;
      const double longitude_delta =
          std::remainder(output_x[row] - expected_x[row], 360.0) *
          std::cos(latitude_radians);
      const double latitude_delta = output_y[row] - expected_y[row];
      error_metres =
          6377397.155 *
          std::hypot(longitude_delta, latitude_delta) *
          3.141592653589793238462643383279502884 / 180.0;
    } else {
      error_metres = std::hypot(output_x[row] - expected_x[row],
                                output_y[row] - expected_y[row]);
    }
    if (!(error_metres <= 1.0e-6)) {
      std::fprintf(stderr,
                   "EPSG:%u -> EPSG:%u row %zu error %.17g metres\n", source,
                   target, row, error_metres);
      std::exit(3);
    }
  }

  if (!inverse) {
    check_cuda(cudaFree(device_out_x), "cudaFree out x");
    check_cuda(cudaFree(device_out_y), "cudaFree out y");
  }
  check_cuda(cudaFree(device_x), "cudaFree x");
  check_cuda(cudaFree(device_y), "cudaFree y");
  check_cuda(cudaFree(device_status), "cudaFree status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

void reject_oversized_grid(CUcontext context, cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan_options options{sizeof(cugeo_proj_plan_options), 4156, 5514,
                               2, 1, 0, 0, 0};
  cugeo_proj_plan* plan = nullptr;
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_plan_create(&options, 0, 0, nullptr,  &plan, &error), error, "large plan");
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                             &prepared, &error),
        error, "large prepare");
  check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr,  &workspace, &error), error,
        "large workspace");

  constexpr size_t count = static_cast<size_t>(INT_MAX) * 256 + 1;
  constexpr size_t numeric_extent = count * sizeof(double);
  auto large_buffer = [](uintptr_t address) {
    return cugeo_proj_buffer{sizeof(cugeo_proj_buffer),
                          0,
                          reinterpret_cast<void*>(address),
                          numeric_extent,
                          0,
                          sizeof(double),
                          count};
  };
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(cugeo_proj_transform_io);
  io.x = large_buffer(UINT64_C(0x100000000000));
  io.y = large_buffer(UINT64_C(0x200000000000));
  io.out_x = large_buffer(UINT64_C(0x300000000000));
  io.out_y = large_buffer(UINT64_C(0x400000000000));
  io.status = cugeo_proj_status_buffer{
      sizeof(cugeo_proj_status_buffer),
      0,
      reinterpret_cast<uint8_t*>(UINT64_C(0x500000000000)),
      count,
      0,
      1,
      count,
  };
  cugeo_proj_execution* execution = nullptr;
  const cugeo_proj_error_code result = cugeo_proj_enqueue(
      prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream), &execution,
      &error);
  if (result == CUGEO_PROJ_SUCCESS || execution != nullptr ||
      std::strstr(error.message, "grid coverage") == nullptr) {
    std::fprintf(stderr,
                 "oversized descriptor was not rejected before pointer use: "
                 "%s\n",
                 error.message);
    std::exit(4);
  }

  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

}  // namespace

int main() {
  if (cuInit(0) != CUDA_SUCCESS) {
    std::puts("UNTESTED: CUDA driver initialization failed");
    return 77;
  }
  int device_count = 0;
  if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count == 0) {
    std::puts("UNTESTED: no CUDA device");
    return 77;
  }
  CUdevice device;
  CUcontext context;
  if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
      cuCtxSetCurrent(context) != CUDA_SUCCESS) {
    std::puts("UNTESTED: CUDA context unavailable");
    return 77;
  }
  cudaStream_t stream;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "stream create");

  run_direction(4156, 5513, kLongitude, kLatitude, kRegularX, kRegularY, false,
                context, stream);
  run_direction(5513, 4156, kRegularX, kRegularY, kLongitude, kLatitude, true,
                context, stream);
  run_direction(4156, 5514, kLongitude, kLatitude, kNorthX, kNorthY, false,
                context, stream);
  run_direction(5514, 4156, kNorthX, kNorthY, kLongitude, kLatitude, true,
                context, stream);
  run_direction(0, 0, kGeosXLongitude, kGeosXLatitude, kGeosXX, kGeosXY,
                false, context, stream, kGeographicWgs84, kGeosSweepX);
  run_direction(0, 0, kGeosXX, kGeosXY, kGeosXLongitude, kGeosXLatitude, true,
                context, stream, kGeosSweepX, kGeographicWgs84);
  run_direction(0, 0, kGeosYLongitude, kGeosYLatitude, kGeosYX, kGeosYY,
                false, context, stream, kGeographicWgs84, kGeosSweepY);
  run_direction(0, 0, kGeosYX, kGeosYY, kGeosYLongitude, kGeosYLatitude, true,
                context, stream, kGeosSweepY, kGeographicWgs84);
  run_direction(0, 0, kGeosRejectedX, kGeosRejectedY, kLongitude, kLatitude,
                true, context, stream, kGeosSweepY, kGeographicWgs84,
                kGeosRejectedStatus);
  run_direction(0, 0, kGeosBoundaryX, kGeosBoundaryY,
                kGeosBoundaryLongitude, kGeosBoundaryLatitude, true, context,
                stream, kGeosSweepY, kGeographicWgs84,
                kGeosBoundaryStatus);
  reject_oversized_grid(context, stream);

  check_cuda(cudaStreamDestroy(stream), "stream destroy");
  cuDevicePrimaryCtxRelease(device);
  std::puts("PASS: Krovak EPSG:5513/5514 and Geostationary sweep X/Y "
            "forward/inverse, exact in-place, and oversized-grid rejection");
  return 0;
}
