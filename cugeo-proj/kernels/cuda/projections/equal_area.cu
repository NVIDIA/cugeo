// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 Albers Equal Area, Cylindrical Equal Area, and Lambert
// Azimuthal Equal Area kernels.
//
// The projection formulas are based on standard PROJ formulations.
// PROJ auth.cpp and projections/{aea,cea,laea}.cpp supply the selected
// operation's q ordering, authalic inverse, and polar-limit behavior.
// Modified for cugeo-proj's prepared parameters, strided buffers, validity,
// row-status, domain, in-place, checked-solver, and caller-stream contracts.
// Licensed under Apache-2.0 with PROJ's MIT terms; see
// THIRD_PARTY_NOTICES.md.

#include "../common/runtime.cuh"
#include "../common/qualification_telemetry.cuh"
#include "equal_area/authalic.cuh"
#include "equal_area/parameters.cuh"
#include "equal_area/rows.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

template <uint32_t Method, uint32_t Mode, uint32_t Direction,
          bool HasGap = false, bool ExactCustomOblique = false>
__global__ __launch_bounds__(kThreads) void equal_area_kernel(
    cugeo_proj_device_io io, EqualAreaParameters parameters) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;

  // Load both inputs before either output write so exact in-place x/y layouts
  // are safe. Partial overlap is rejected by the ABI validation layer.
  const double first = cugeo_proj_load64(io.x, row);
  const double second = cugeo_proj_load64(io.y, row);
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;

  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    RowResult result;
    if constexpr (Direction == 1) {
      result = forward_row<Method, Mode, HasGap, ExactCustomOblique>(
          first, second, parameters, &out_first, &out_second);
    } else {
      result = inverse_row<Method, Mode, ExactCustomOblique>(
          first, second, parameters, &out_first, &out_second);
    }
    status = static_cast<uint8_t>(result);
  }

  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  cugeo_proj_store64(io.out_x, row, out_first);
  cugeo_proj_store64(io.out_y, row, out_second);
  cugeo_proj_status_at(io.status, row, status);
}

// The ABI validator has already proved bounds and overlap. Direct indexing for
// the common no-validity fp64 shape removes descriptor offsets and strides
// while preserving status writes and exact in-place execution: both inputs are
// loaded before either output store.
template <uint32_t Method, uint32_t Mode, uint32_t Direction,
          bool HasGap = false, bool ExactCustomOblique = false>
__global__ __launch_bounds__(kThreads) void equal_area_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count,
    EqualAreaParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  const double first = input_x[row];
  const double second = input_y[row];
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    RowResult result;
    if constexpr (Direction == 1) {
      result = forward_row<Method, Mode, HasGap, ExactCustomOblique>(
          first, second, parameters, &out_first, &out_second);
    } else {
      result = inverse_row<Method, Mode, ExactCustomOblique>(
          first, second, parameters, &out_first, &out_second);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  output_x[row] = out_first;
  output_y[row] = out_second;
  statuses[row] = status;
}

// This exact public profile is selected on the host with every plan slot
// checked by valid_parameters. Compile-time setup constants remove the general 232-byte
// launch payload and fold the cold-path profile test without changing row,
// status, or exact in-place semantics.
__global__ __launch_bounds__(kThreads) void
custom_oblique_laea_forward_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const double lon = input_x[row];
  const double lat = input_y[row];
  double x = NAN;
  double y = NAN;
  uint8_t status;
  if (!isfinite(lon) || !isfinite(lat)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    const EqualAreaParameters parameters{
        kWgs84A,
        kNiwaE,
        kNiwaEs,
        kCustomObliqueLaeaLam0,
        0.0,
        0.0,
        -180.0,
        180.0,
        -90.0,
        90.0,
        -100'000'000.0,
        100'000'000.0,
        -100'000'000.0,
        100'000'000.0,
        kCustomObliqueLaeaPreparedRq,
        kCustomObliqueLaeaD,
        kNiwaQp,
        kPreparedCustomObliqueLaeaSinBeta0,
        kPreparedCustomObliqueLaeaCosBeta0,
        kCustomObliqueLaeaPhi0,
        kPreparedCustomObliqueLaeaBeta0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    };
    status = static_cast<uint8_t>(
        forward_row<kLambertAzimuthalEqualArea, kLaeaOblique, false, true>(
            lon, lat, parameters, &x, &y));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    x = NAN;
    y = NAN;
  }
  output_x[row] = x;
  output_y[row] = y;
  statuses[row] = status;
}

// EPSG:9191's exact registered forward domain excludes both poles and keeps
// C-nq strictly positive. Specializing those invariants removes the general
// parameter payload and unreachable recovery branches from its hot path. The
// public status and exact in-place contracts remain identical.
__global__ __launch_bounds__(kThreads) void niwa_forward_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  const double lon = input_x[row];
  const double lat = input_y[row];
  double x = NAN;
  double y = NAN;
  uint8_t status = CUGEO_PROJ_ROW_OK;
  if (!isfinite(lon) || !isfinite(lat)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else if (lon < -180.0 || lon > 180.0 || lat < -60.0 || lat > -25.0 ||
             (lon > -169.99 && lon < 155.0)) {
    status = cugeo_proj_geographic_bound_status(lon, lat);
  } else {
    double lam = lon * kDegreesToRadians - kNiwaLam0;
    if (lam < -kPi) {
      lam += kTwoPi;
    } else if (lam > kPi) {
      lam -= kTwoPi;
    }
    const double q = authalic_q(sin(lat * kDegreesToRadians), kNiwaE, kNiwaEs);
    const double rho = sqrt(kNiwaC - kNiwaN * q) / kNiwaN;
    double sine_theta, cosine_theta;
    sincos(kNiwaN * lam, &sine_theta, &cosine_theta);
    x = kNiwaA * (rho * sine_theta);
    y = kNiwaA * fma(-rho, cosine_theta, kNiwaRho0);
  }
  output_x[row] = x;
  output_y[row] = y;
  statuses[row] = status;
}

__global__ __launch_bounds__(kThreads) void niwa_forward_descriptor_kernel(
    cugeo_proj_device_io io) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const double lon = cugeo_proj_load64(io.x, row);
  const double lat = cugeo_proj_load64(io.y, row);
  double x = NAN;
  double y = NAN;
  uint8_t status = CUGEO_PROJ_ROW_OK;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(lon) || !isfinite(lat)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else if (lon < -180.0 || lon > 180.0 || lat < -60.0 || lat > -25.0 ||
             (lon > -169.99 && lon < 155.0)) {
    status = cugeo_proj_geographic_bound_status(lon, lat);
  } else {
    double lam = lon * kDegreesToRadians - kNiwaLam0;
    if (lam < -kPi) lam += kTwoPi;
    else if (lam > kPi) lam -= kTwoPi;
    const double q = authalic_q(sin(lat * kDegreesToRadians), kNiwaE, kNiwaEs);
    const double rho = sqrt(kNiwaC - kNiwaN * q) / kNiwaN;
    double sine_theta, cosine_theta;
    sincos(kNiwaN * lam, &sine_theta, &cosine_theta);
    x = kNiwaA * (rho * sine_theta);
    y = kNiwaA * fma(-rho, cosine_theta, kNiwaRho0);
  }
  if (status != CUGEO_PROJ_ROW_OK) x = y = NAN;
  cugeo_proj_store64(io.out_x, row, x);
  cugeo_proj_store64(io.out_y, row, y);
  cugeo_proj_status_at(io.status, row, status);
}

// The exact custom Albers and EPSG:6933 forward domains exclude the poles and
// keep every intermediate finite. Embedding their immutable constants avoids
// the general parameter payload and its unreachable recovery branches while
// preserving status writes and exact in-place execution.
template <uint32_t Method>
__global__ __launch_bounds__(kThreads)
void exact_ellipsoidal_forward_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  const double lon = input_x[row];
  const double lat = input_y[row];
  double x = NAN;
  double y = NAN;
  uint8_t status = CUGEO_PROJ_ROW_OK;
  if (!isfinite(lon) || !isfinite(lat)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else if constexpr (Method == kAlbersEqualArea) {
    if (lon < -130.0 || lon > -60.0 || lat < 10.0 || lat > 60.0) {
      status = cugeo_proj_geographic_bound_status(lon, lat);
    } else {
      const double lam = lon * kDegreesToRadians - kCustomAeaLam0;
      const double q =
          authalic_q(sin(lat * kDegreesToRadians), kNiwaE, kNiwaEs);
      const double rho = sqrt(kCustomAeaC - kCustomAeaN * q) / kCustomAeaN;
      double sine_theta, cosine_theta;
      sincos(kCustomAeaN * lam, &sine_theta, &cosine_theta);
      x = kNiwaA * (rho * sine_theta);
      y = kNiwaA * fma(-rho, cosine_theta, kCustomAeaRho0);
    }
  } else {
    if (lon < -180.0 || lon > 180.0 || lat < -86.0 || lat > 86.0) {
      status = cugeo_proj_geographic_bound_status(lon, lat);
    } else {
      const double lam = lon * kDegreesToRadians;
      const double q =
          authalic_q(sin(lat * kDegreesToRadians), kNiwaE, kNiwaEs);
      x = kNiwaA * (kEpsg6933K0 * lam);
      y = kNiwaA * (0.5 * q / kEpsg6933K0);
    }
  }
  output_x[row] = x;
  output_y[row] = y;
  statuses[row] = status;
}

template <uint32_t Method>
__global__ __launch_bounds__(kThreads)
void exact_ellipsoidal_forward_descriptor_kernel(cugeo_proj_device_io io) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const double lon = cugeo_proj_load64(io.x, row);
  const double lat = cugeo_proj_load64(io.y, row);
  double x = NAN;
  double y = NAN;
  uint8_t status = CUGEO_PROJ_ROW_OK;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(lon) || !isfinite(lat)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else if constexpr (Method == kAlbersEqualArea) {
    if (lon < -130.0 || lon > -60.0 || lat < 10.0 || lat > 60.0) {
      status = cugeo_proj_geographic_bound_status(lon, lat);
    } else {
      const double lam = lon * kDegreesToRadians - kCustomAeaLam0;
      const double q = authalic_q(sin(lat * kDegreesToRadians), kNiwaE, kNiwaEs);
      const double rho = sqrt(kCustomAeaC - kCustomAeaN * q) / kCustomAeaN;
      double sine_theta, cosine_theta;
      sincos(kCustomAeaN * lam, &sine_theta, &cosine_theta);
      x = kNiwaA * (rho * sine_theta);
      y = kNiwaA * fma(-rho, cosine_theta, kCustomAeaRho0);
    }
  } else if (lon < -180.0 || lon > 180.0 || lat < -86.0 || lat > 86.0) {
    status = cugeo_proj_geographic_bound_status(lon, lat);
  } else {
    const double lam = lon * kDegreesToRadians;
    const double q = authalic_q(sin(lat * kDegreesToRadians), kNiwaE, kNiwaEs);
    x = kNiwaA * (kEpsg6933K0 * lam);
    y = kNiwaA * (0.5 * q / kEpsg6933K0);
  }
  if (status != CUGEO_PROJ_ROW_OK) x = y = NAN;
  cugeo_proj_store64(io.out_x, row, x);
  cugeo_proj_store64(io.out_y, row, y);
  cugeo_proj_status_at(io.status, row, status);
}

__device__ __forceinline__ RowResult finish_custom_aea_inverse(
    double lam, double phi, double* out_lon, double* out_lat) {
  const double unwrapped = lam + kCustomAeaLam0;
  const double wrapped = unwrapped - kTwoPi * rint(unwrapped / kTwoPi);
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON * kPi) {
    lon = copysign(180.0, unwrapped);
  }
  lon += 360.0 * rint((-95.0 - lon) / 360.0);
  lon = snap_geographic_boundary(lon, -130.0, -60.0);
  double lat = snap_geographic_boundary(phi * kRadiansToDegrees, 10.0, 60.0);
  if (!isfinite(lon) || !isfinite(lat)) return RowResult::kNumericalFailure;
  if (lon < -130.0 || lon > -60.0 || lat < 10.0 || lat > 60.0) {
    return RowResult::kOutsideLimits;
  }
  *out_lon = lon;
  *out_lat = lat;
  return RowResult::kOk;
}

__device__ __forceinline__ RowResult custom_aea_ellipsoidal_inverse_row(
    double x, double y, double* out_lon, double* out_lat) {
  if (x < -100'000'000.0 || x > 100'000'000.0 ||
      y < -100'000'000.0 || y > 100'000'000.0) {
    return RowResult::kOutsideLimits;
  }
  const double normalized_x = x * kCustomAeaInverseA;
  const double normalized_y = y * kCustomAeaInverseA;
  const double dy = kCustomAeaRho0 - normalized_y;
  const double rho = hypot(normalized_x, dy);
  if (rho == 0.0) {
    return finish_custom_aea_inverse(0.0, kHalfPi, out_lon, out_lat);
  }
  const double lam = atan2(normalized_x, dy) * kCustomAeaInverseN;
  double q = (kCustomAeaC - (rho * kCustomAeaN) *
                                     (rho * kCustomAeaN)) *
             kCustomAeaInverseN;
  snap_authalic_pole(&q, kNiwaQp);
  if (fabs(q) > kNiwaQp) return RowResult::kOutsideLimits;
  double phi;
  if (!inverse_authalic_q(q, kNiwaQp, kNiwaE, kNiwaEs,
                          kCustomAeaInverseE,
                          kCustomAeaInverseTwoOneMinusEs, -1.0, &phi)) {
    return RowResult::kNumericalFailure;
  }
  return finish_custom_aea_inverse(lam, phi, out_lon, out_lat);
}

__global__ __launch_bounds__(kThreads) void
custom_aea_ellipsoidal_inverse_contiguous_kernel(
    const double* input_x, const double* input_y, double* output_x,
    double* output_y, uint8_t* statuses, size_t count) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  const double x = input_x[row];
  const double y = input_y[row];
  double lon = NAN;
  double lat = NAN;
  uint8_t status;
  if (!isfinite(x) || !isfinite(y)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(
        custom_aea_ellipsoidal_inverse_row(x, y, &lon, &lat));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    lon = NAN;
    lat = NAN;
  }
  output_x[row] = lon;
  output_y[row] = lat;
  statuses[row] = status;
}

__global__ __launch_bounds__(kThreads) void
custom_aea_ellipsoidal_inverse_descriptor_kernel(cugeo_proj_device_io io) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const double x = cugeo_proj_load64(io.x, row);
  const double y = cugeo_proj_load64(io.y, row);
  double lon = NAN;
  double lat = NAN;
  uint8_t status;
  if (!cugeo_proj_valid_at(io.has_input_validity ? &io.input_validity : nullptr,
                        row)) {
    status = CUGEO_PROJ_ROW_NULL_INPUT;
  } else if (!isfinite(x) || !isfinite(y)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(
        custom_aea_ellipsoidal_inverse_row(x, y, &lon, &lat));
  }
  if (status != CUGEO_PROJ_ROW_OK) lon = lat = NAN;
  cugeo_proj_store64(io.out_x, row, lon);
  cugeo_proj_store64(io.out_y, row, lat);
  cugeo_proj_status_at(io.status, row, status);
}

__host__ bool contiguous_without_validity(const cugeo_proj_device_io& io) {
  return !io.has_input_validity && !io.has_output_validity &&
         io.x.stride_bytes == sizeof(double) &&
         io.y.stride_bytes == sizeof(double) &&
         io.out_x.stride_bytes == sizeof(double) &&
         io.out_y.stride_bytes == sizeof(double) &&
         io.status.stride_bytes == sizeof(uint8_t);
}

template <uint32_t Method, uint32_t Mode, uint32_t Direction,
          bool HasGap = false, bool ExactCustomOblique = false>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const EqualAreaParameters& parameters,
                              unsigned blocks, cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (contiguous_without_validity(io)) {
    const auto* input_x = reinterpret_cast<const double*>(
        static_cast<const char*>(io.x.data) + io.x.offset_bytes);
    const auto* input_y = reinterpret_cast<const double*>(
        static_cast<const char*>(io.y.data) + io.y.offset_bytes);
    auto* output_x = reinterpret_cast<double*>(
        static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
    auto* output_y = reinterpret_cast<double*>(
        static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
    auto* statuses = io.status.data + io.status.offset_bytes;
    equal_area_contiguous_kernel<Method, Mode, Direction, HasGap,
                                 ExactCustomOblique>
        <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x, output_y,
                                         statuses, io.x.count, parameters);
  } else {
    equal_area_kernel<Method, Mode, Direction, HasGap, ExactCustomOblique>
        <<<blocks, kThreads, 0, stream>>>(io, parameters);
  }
  return cugeo_proj_cuda_launch_result();
}

template <uint32_t Method, uint32_t Mode, bool HasGap = false,
          bool ExactCustomOblique = false>
cudaError_t launch_direction(cugeo_proj_device_io io,
                             const EqualAreaParameters& parameters,
                             uint32_t direction, unsigned blocks,
                             cudaStream_t stream) {
  if (direction == 1) {
    return launch_projection<Method, Mode, 1, HasGap, ExactCustomOblique>(
        io, parameters, blocks, stream);
  }
  return launch_projection<Method, Mode, 2, HasGap, ExactCustomOblique>(
      io, parameters, blocks, stream);
}

cudaError_t launch_selected(cugeo_proj_device_io io,
                            const EqualAreaParameters& parameters,
                            uint32_t method, uint32_t profile_variant,
                            uint32_t mode,
                            uint32_t direction, unsigned blocks,
                            cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (method == kAlbersEqualArea) {
    if (direction == 1 &&
        profile_variant == CUGEO_PROJ_CUDA_VARIANT_ALBERS_EQUAL_AREA_PROFILE_NIWA) {
      if (!contiguous_without_validity(io)) {
        niwa_forward_descriptor_kernel<<<blocks, kThreads, 0, stream>>>(io);
        return cugeo_proj_cuda_launch_result();
      }
      const auto* input_x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* input_y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* output_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* output_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* statuses = io.status.data + io.status.offset_bytes;
      niwa_forward_contiguous_kernel<<<blocks, kThreads, 0, stream>>>(
          input_x, input_y, output_x, output_y, statuses, io.x.count);
      return cugeo_proj_cuda_launch_result();
    }
    if (direction == 1 &&
        profile_variant ==
            CUGEO_PROJ_CUDA_VARIANT_ALBERS_EQUAL_AREA_PROFILE_CUSTOM_ELLIPSOIDAL_NORTH) {
      if (!contiguous_without_validity(io)) {
        exact_ellipsoidal_forward_descriptor_kernel<kAlbersEqualArea>
            <<<blocks, kThreads, 0, stream>>>(io);
        return cugeo_proj_cuda_launch_result();
      }
      const auto* input_x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* input_y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* output_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* output_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* statuses = io.status.data + io.status.offset_bytes;
      exact_ellipsoidal_forward_contiguous_kernel<kAlbersEqualArea>
          <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x,
                                            output_y, statuses, io.x.count);
      return cugeo_proj_cuda_launch_result();
    }
    if (direction == 2 &&
        profile_variant ==
            CUGEO_PROJ_CUDA_VARIANT_ALBERS_EQUAL_AREA_PROFILE_CUSTOM_ELLIPSOIDAL_NORTH) {
      if (!contiguous_without_validity(io)) {
        custom_aea_ellipsoidal_inverse_descriptor_kernel
            <<<blocks, kThreads, 0, stream>>>(io);
        return cugeo_proj_cuda_launch_result();
      }
      const auto* input_x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* input_y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* output_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* output_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* statuses = io.status.data + io.status.offset_bytes;
      custom_aea_ellipsoidal_inverse_contiguous_kernel
          <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x,
                                            output_y, statuses, io.x.count);
      return cugeo_proj_cuda_launch_result();
    }
    if (parameters.p18 < parameters.p19) {
      return launch_direction<kAlbersEqualArea, 0, true>(
          io, parameters, direction, blocks, stream);
    }
    return launch_direction<kAlbersEqualArea, 0, false>(
        io, parameters, direction, blocks, stream);
  }
  if (method == kCylindricalEqualArea) {
    if (direction == 1 &&
        profile_variant ==
            CUGEO_PROJ_CUDA_VARIANT_CYLINDRICAL_EQUAL_AREA_PROFILE_EPSG_6933) {
      if (!contiguous_without_validity(io)) {
        exact_ellipsoidal_forward_descriptor_kernel<kCylindricalEqualArea>
            <<<blocks, kThreads, 0, stream>>>(io);
        return cugeo_proj_cuda_launch_result();
      }
      const auto* input_x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* input_y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* output_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* output_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* statuses = io.status.data + io.status.offset_bytes;
      exact_ellipsoidal_forward_contiguous_kernel<kCylindricalEqualArea>
          <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x,
                                            output_y, statuses, io.x.count);
      return cugeo_proj_cuda_launch_result();
    }
    return launch_direction<kCylindricalEqualArea, 0>(io, parameters, direction,
                                                      blocks, stream);
  }
  if (profile_variant ==
      CUGEO_PROJ_CUDA_VARIANT_LAMBERT_AZIMUTHAL_EQUAL_AREA_CUSTOM_WGS84_OBLIQUE) {
    if (direction == 1 && contiguous_without_validity(io)) {
      const auto* input_x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* input_y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* output_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* output_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* statuses = io.status.data + io.status.offset_bytes;
      custom_oblique_laea_forward_contiguous_kernel
          <<<blocks, kThreads, 0, stream>>>(input_x, input_y, output_x, output_y,
                                            statuses, io.x.count);
      return cugeo_proj_cuda_launch_result();
    }
    return launch_direction<kLambertAzimuthalEqualArea, kLaeaOblique, false,
                            true>(io, parameters, direction, blocks, stream);
  }
  switch (mode) {
    case kLaeaOblique:
      return launch_direction<kLambertAzimuthalEqualArea, kLaeaOblique>(
          io, parameters, direction, blocks, stream);
    case kLaeaEquatorial:
      return launch_direction<kLambertAzimuthalEqualArea, kLaeaEquatorial>(
          io, parameters, direction, blocks, stream);
    case kLaeaNorthPole:
      return launch_direction<kLambertAzimuthalEqualArea, kLaeaNorthPole>(
          io, parameters, direction, blocks, stream);
    case kLaeaSouthPole:
      return launch_direction<kLambertAzimuthalEqualArea, kLaeaSouthPole>(
          io, parameters, direction, blocks, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

EqualAreaParameters load_parameters(const cugeo_proj_cuda_plan& plan) {
  const double* values = plan.parameters;
  const double es = values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_ECCENTRICITY_SQUARED];
  const double p14 = plan.method == kAlbersEqualArea
                         ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_CONE_CONSTANT]
                         : plan.method == kCylindricalEqualArea
                               ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_CEA_AUTHALIC_Q_AT_POLE]
                               : values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_LAEA_NORMALIZED_AUTHALIC_RADIUS];
  const double p15 = plan.method == kAlbersEqualArea
                         ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_AUTHALIC_CONE_CONSTANT]
                         : plan.method == kCylindricalEqualArea
                               ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_CEA_STANDARD_PARALLEL_SCALE]
                               : values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_LAEA_AXIS_ADJUSTMENT];
  const double p16 = plan.method == kAlbersEqualArea
                         ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_NORMALIZED_ORIGIN_RADIUS]
                         : plan.method == kCylindricalEqualArea
                               ? 0.0
                               : values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_LAEA_AUTHALIC_Q_AT_POLE];
  const double p17 = plan.method == kAlbersEqualArea
                         ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_AUTHALIC_Q_AT_POLE]
                         : plan.method == kCylindricalEqualArea
                               ? 0.0
                               : values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_LAEA_SINE_AUTHALIC_ORIGIN_LATITUDE];
  const double p18 = plan.method == kAlbersEqualArea
                         ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_EXCLUDED_LONGITUDE_UPPER_DEGREES]
                         : plan.method == kCylindricalEqualArea
                               ? 0.0
                               : values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_LAEA_COSINE_AUTHALIC_ORIGIN_LATITUDE];
  const double p19 = plan.method == kAlbersEqualArea
                         ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_EXCLUDED_LONGITUDE_LOWER_DEGREES]
                         : plan.method == kCylindricalEqualArea
                               ? 0.0
                               : values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_LAEA_GEODETIC_ORIGIN_LATITUDE_RADIANS];
  const double p20 = plan.method == kLambertAzimuthalEqualArea
                         ? values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_LAEA_AUTHALIC_ORIGIN_LATITUDE_RADIANS]
                         : 0.0;
  const double es2 = es * es;
  const double es3 = es2 * es;
  return EqualAreaParameters{
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_SEMI_MAJOR_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_ECCENTRICITY], es,
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_CENTRAL_MERIDIAN_RADIANS],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_FALSE_EASTING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_FALSE_NORTHING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_FORWARD_LONGITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_FORWARD_LONGITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_FORWARD_LATITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_FORWARD_LATITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_INVERSE_X_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_INVERSE_X_MAX_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_INVERSE_Y_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_INVERSE_Y_MAX_METRES], p14, p15,
      p16, p17, p18, p19, p20,
      1.0 / values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_SEMI_MAJOR_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_ECCENTRICITY] == 0.0
          ? 0.0
          : 1.0 / values[CUGEO_PROJ_CUDA_SLOT_EQUAL_AREA_AEA_ECCENTRICITY],
      0.5 / (1.0 - es), p14 == 0.0 ? 0.0 : 1.0 / p14,
      p15 == 0.0 ? 0.0 : 1.0 / p15,
      es * (0.33333333333333333333 +
            es * (0.17222222222222222222 + es * 0.10257936507936507936)),
      es2 * (0.06388888888888888888 +
             es * 0.06640211640211640211),
      es3 * 0.01677689594356261023,
  };
}

uint32_t laea_mode(const cugeo_proj_cuda_plan& plan) {
  return plan.method == kLambertAzimuthalEqualArea
             ? (plan.variant ==
                        CUGEO_PROJ_CUDA_VARIANT_LAMBERT_AZIMUTHAL_EQUAL_AREA_CUSTOM_WGS84_OBLIQUE
                    ? kLaeaOblique
                    : plan.variant)
             : 0;
}

}  // namespace

#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
extern "C" cudaError_t cugeo_proj_qualification_configure_equal_area(
    CugeoProjQualificationSolverRecord* records, uint32_t record_count,
    uint32_t forced_iteration_cap, cudaStream_t stream) {
  return cugeo_proj_qualification_configure_translation_unit(
      records, record_count, forced_iteration_cap, stream);
}
#endif

// Accepts a plan whose header, parameters and variant the equal-area launch
// can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_equal_area(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr || plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2)) {
    return cudaErrorInvalidValue;
  }
  if (plan->method != kAlbersEqualArea &&
      plan->method != kCylindricalEqualArea &&
      plan->method != kLambertAzimuthalEqualArea) {
    return cudaErrorInvalidValue;
  }

  const EqualAreaParameters parameters = load_parameters(*plan);
  const uint32_t mode = laea_mode(*plan);
  if (!valid_parameters(parameters, plan->method, mode)) {
    return cudaErrorInvalidValue;
  }
  if ((plan->method == kAlbersEqualArea &&
       plan->variant >
           CUGEO_PROJ_CUDA_VARIANT_ALBERS_EQUAL_AREA_PROFILE_CUSTOM_ELLIPSOIDAL_NORTH) ||
      (plan->method == kCylindricalEqualArea &&
       plan->variant >
           CUGEO_PROJ_CUDA_VARIANT_CYLINDRICAL_EQUAL_AREA_PROFILE_EPSG_6933) ||
      (plan->method == kLambertAzimuthalEqualArea &&
       plan->variant >
           CUGEO_PROJ_CUDA_VARIANT_LAMBERT_AZIMUTHAL_EQUAL_AREA_CUSTOM_WGS84_OBLIQUE)) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

extern "C" cudaError_t cugeo_proj_launch_equal_area(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan* plan, cudaStream_t stream) {
  const EqualAreaParameters parameters = load_parameters(*plan);
  const uint32_t mode = laea_mode(*plan);
  if (io.x.count == 0) return cudaSuccess;

  const size_t block_count =
      io.x.count / kThreads + (io.x.count % kThreads != 0);
  if (block_count >
      static_cast<size_t>(std::numeric_limits<int>::max())) {
    return cudaErrorInvalidConfiguration;
  }
  const unsigned blocks = static_cast<unsigned>(block_count);

  unsigned validity_blocks = 0;
  if (io.has_output_validity) {
    if (io.x.count >
        std::numeric_limits<size_t>::max() - io.output_validity.bit_offset) {
      return cudaErrorInvalidConfiguration;
    }
    const size_t end_bit = io.output_validity.bit_offset + io.x.count;
    const size_t first_byte = io.output_validity.bit_offset / 8;
    const size_t last_byte = end_bit / 8 + (end_bit % 8 != 0);
    const size_t byte_count = last_byte - first_byte;
    const size_t validity_block_count =
        byte_count / kThreads + (byte_count % kThreads != 0);
    if (validity_block_count >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
      return cudaErrorInvalidConfiguration;
    }
    validity_blocks = static_cast<unsigned>(validity_block_count);
  }

  cudaError_t result = launch_selected(io, parameters, plan->method,
                                       plan->variant, mode, plan->direction,
                                       blocks, stream);
  if (result != cudaSuccess) return result;
  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
