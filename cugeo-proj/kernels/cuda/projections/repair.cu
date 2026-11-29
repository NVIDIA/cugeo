// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 Oblique Stereographic and Winkel Tripel kernels.
//
// The equations are independently implemented from EPSG method 9809 and the
// projection behavior documented by PROJ 9.4.0. The bounded Winkel inverse is
// derived from the projection's analytic Jacobian. PROJ was reviewed as a
// behavioral and performance reference.

#include "../common/runtime.cuh"
#include "../common/qualification_telemetry.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr uint32_t kMethodSterea = 23;
constexpr uint32_t kMethodWintri = 24;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
constexpr double kPoleInterior =
    1.570796326794896335954210272944995426;  // nextafter(pi/2, 0)
constexpr unsigned kThreads = 256;
#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
constexpr uint32_t kTelemetryStereaConformalInverse = 13;
constexpr uint32_t kTelemetryWintriGeneralInverse = 15;
constexpr uint32_t kTelemetryWintriColdInverse = 16;
constexpr uint32_t kTelemetryWintriAntimeridianInverse = 17;
#endif

// Private cugeo_proj_cuda_plan argument layout version 2. Method identifiers are
// canonical family IDs; a family variant uses the generated algorithm slot.
//
// Oblique Stereographic, method 23, variant 0 (ellipsoidal EPSG:9809):
//   0  a                            semi-major axis, metres
//   1  e                            eccentricity
//   2  k0                           scale at natural origin
//   3  lam0                         longitude of natural origin, radians
//   4  x0                           false easting, metres
//   5  y0                           false northing, metres
//   6  C                            Gauss longitude/latitude multiplier
//   7  inverse_C                    reciprocal of C
//   8  R                            Gauss sphere radius divided by a
//   9  two_R                        2*R
//  10  log_K                        log-domain Gauss origin constant
//  11  sin_chi0                     conformal origin sine
//  12  cos_chi0                     conformal origin cosine
//  13..16                           forward lon/lat bounds, degrees
//  17..20                           inverse x/y bounds, metres
//  21  maximum_projected_radius     qualified radius about false origin, m
//  22  projected_residual_budget    inverse forward-residual budget, m
//  23  geographic_correction_budget inverse latitude-correction budget, m
//  47  variant                      0 = ellipsoidal EPSG:9809
//
// Winkel Tripel, method 24, variant 0 (spherical):
//   0  a                            sphere/authalic radius, metres
//   1  lat1                         standard parallel, radians
//   2  cos_lat1                     cos(lat1), strictly positive
//   3  lam0                         central meridian, radians
//   4  x0                           false easting, metres
//   5  y0                           false northing, metres
//   6..9                            forward lon/lat bounds, degrees
//  10..13                           inverse x/y bounds, metres
//  14  projected_residual_budget    final forward-residual budget, metres
//  15  geographic_correction_budget final local correction budget, metres
//  16  minimum_relative_determinant |det(J)| / ||J||_F^2 threshold
//  17  series_alpha_squared         inclusive B/G series crossover
//  47  variant                      0 = spherical analytic-Jacobian inverse
//
// Axis and unit normalization remain separate prepared stages. These kernels
// consume/produce longitude-latitude degrees and easting-northing metres.
struct StereaParameters {
  double a;
  double e;
  double k0;
  double lam0;
  double x0;
  double y0;
  double C;
  double inverse_C;
  double R;
  double two_R;
  double log_K;
  double sin_chi0;
  double cos_chi0;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
  double maximum_projected_radius;
  double projected_residual_budget;
  double geographic_correction_budget;
  double variant;
};

template <int Profile>
__host__ __device__ constexpr StereaParameters exact_sterea_parameters() {
  if constexpr (Profile == 0) {
    return {
        0x1.854a640000000p+22,  0x1.4f21a3cdaaf9ap-4,
        0x1.fff3eda30629ep-1,   0x1.8127bcdec44f7p-4,
        0x1.2ebc000000000p+17, 0x1.c426000000000p+18,
        0x1.001f47a36128ap+0,   0x1.ffc1785d29ecfp-1,
        0x1.003615cfa299cp+0,   0x1.003615cfa299cp+1,
        0x1.f0249fc99ee00p-9,   0x1.942052237d0b0p-1,
        0x1.3a5db1126ef98p-1,   0x1.999999999999ap+1,
        0x1.ce147ae147ae1p+2,   0x1.9600000000000p+5,
        0x1.ad9999999999ap+5,   -0x1.15ffa7a4a692cp+16,
        0x1.743be9e929a4bp+18,  0x1.ce902c2dacb6ap+17,
        0x1.5081f4f494d26p+19,  0x1.b9bbd3d253496p+17,
        0x1.0c6f7a0b5ed8dp-23,  0x1.0c6f7a0b5ed8dp-22,
        0.0,
    };
  } else {
    return {
        0x1.853ed49eb851fp+22,  0x1.4ea1562499f53p-4,
        0x1.fff3eda30629ep-1,   0x1.8127bcdec44f7p-4,
        0x1.2ebc000000000p+17, 0x1.c426000000000p+18,
        0x1.001f2f8ce57b6p+0,  0x1.ffc1a87e621bep-1,
        0x1.0035ec8a2a60fp+0,  0x1.0035ec8a2a60fp+1,
        0x1.eea8e091cd800p-9,   0x1.9420782561788p-1,
        0x1.3a5d80365c804p-1,   0x1.999999999999ap+1,
        0x1.ce147ae147ae1p+2,   0x1.9600000000000p+5,
        0x1.ad9999999999ap+5,   -0x1.15e4eee41eeb2p+16,
        0x1.74353bb907bacp+18,  0x1.ce9d888df08a7p+17,
        0x1.507e9ddc83dd6p+19,  0x1.b9ae77720f759p+17,
        0x1.0c6f7a0b5ed8dp-23,  0x1.0c6f7a0b5ed8dp-22,
        0.0,
    };
  }
}

struct WintriParameters {
  double a;
  double inverse_a;
  double lat1;
  double cos_lat1;
  double lam0;
  double x0;
  double y0;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
  double projected_residual_budget;
  double geographic_correction_budget;
  double normalized_residual_budget;
  double normalized_correction_budget;
  double maximum_x;
  double minimum_relative_determinant;
  double series_alpha_squared;
  double variant;
};

enum class RowResult : uint8_t {
  kOk = CUGEO_PROJ_ROW_OK,
  kOutOfDomain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  kOutsideLimits = CUGEO_PROJ_ROW_OUTSIDE_LIMITS,
  kNumericalFailure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

__host__ inline bool finite(double value) { return std::isfinite(value); }

__host__ inline bool ordered_finite(double lower, double upper) {
  return finite(lower) && finite(upper) && lower <= upper;
}

__host__ bool valid_sterea_parameters(const StereaParameters& p) {
  const double unit_circle =
      fma(p.sin_chi0, p.sin_chi0, p.cos_chi0 * p.cos_chi0);
  return p.variant == 0.0 && finite(p.a) && p.a > 0.0 && finite(p.e) &&
         p.e >= 0.0 && p.e < 1.0 && finite(p.k0) && p.k0 > 0.0 &&
         finite(p.lam0) && finite(p.x0) && finite(p.y0) && finite(p.C) &&
         p.C > 0.0 && finite(p.inverse_C) && p.inverse_C > 0.0 &&
         fabs(p.C * p.inverse_C - 1.0) <= 32.0 * DBL_EPSILON &&
         finite(p.R) && p.R > 0.0 && finite(p.two_R) && p.two_R > 0.0 &&
         fabs(p.two_R - 2.0 * p.R) <=
             32.0 * DBL_EPSILON * fmax(1.0, p.two_R) &&
         finite(p.log_K) && finite(p.sin_chi0) && finite(p.cos_chi0) &&
         fabs(unit_circle - 1.0) <= 64.0 * DBL_EPSILON &&
         ordered_finite(p.forward_lon_min, p.forward_lon_max) &&
         ordered_finite(p.forward_lat_min, p.forward_lat_max) &&
         p.forward_lat_min >= -90.0 && p.forward_lat_max <= 90.0 &&
         ordered_finite(p.inverse_x_min, p.inverse_x_max) &&
         ordered_finite(p.inverse_y_min, p.inverse_y_max) &&
         finite(p.maximum_projected_radius) &&
         p.maximum_projected_radius > 0.0 &&
         finite(p.projected_residual_budget) &&
         p.projected_residual_budget > 0.0 &&
         p.projected_residual_budget <= 1.0e-6 &&
         finite(p.geographic_correction_budget) &&
         p.geographic_correction_budget > 0.0 &&
         p.geographic_correction_budget <= 1.0e-6;
}

__host__ bool valid_wintri_parameters(const WintriParameters& p) {
  return p.variant == 0.0 && finite(p.a) && p.a > 0.0 && finite(p.lat1) &&
         fabs(p.lat1) < kHalfPi && finite(p.cos_lat1) &&
         p.cos_lat1 > 0.0 &&
         fabs(p.cos_lat1 - cos(p.lat1)) <= 32.0 * DBL_EPSILON &&
         finite(p.lam0) && finite(p.x0) && finite(p.y0) &&
         ordered_finite(p.forward_lon_min, p.forward_lon_max) &&
         ordered_finite(p.forward_lat_min, p.forward_lat_max) &&
         p.forward_lat_min >= -90.0 && p.forward_lat_max <= 90.0 &&
         ordered_finite(p.inverse_x_min, p.inverse_x_max) &&
         ordered_finite(p.inverse_y_min, p.inverse_y_max) &&
         finite(p.projected_residual_budget) &&
         p.projected_residual_budget > 0.0 &&
         p.projected_residual_budget <= 1.0e-6 &&
         finite(p.geographic_correction_budget) &&
         p.geographic_correction_budget > 0.0 &&
         p.geographic_correction_budget <= 1.0e-6 &&
         finite(p.minimum_relative_determinant) &&
         p.minimum_relative_determinant > 0.0 &&
         p.minimum_relative_determinant < 1.0 &&
         finite(p.series_alpha_squared) && p.series_alpha_squared > 0.0 &&
         p.series_alpha_squared <= 0.25;
}

template <typename Parameters>
__device__ __forceinline__ bool geographic_domain(double lon, double lat,
                                                   const Parameters& p) {
  return isfinite(lon) && isfinite(lat) && lon >= p.forward_lon_min &&
         lon <= p.forward_lon_max && lat >= p.forward_lat_min &&
         lat <= p.forward_lat_max;
}

template <typename Parameters>
__device__ __forceinline__ bool projected_domain(double x, double y,
                                                  const Parameters& p) {
  return isfinite(x) && isfinite(y) && x >= p.inverse_x_min &&
         x <= p.inverse_x_max && y >= p.inverse_y_min &&
         y <= p.inverse_y_max;
}

__device__ __forceinline__ double normalized_delta_longitude(double lon,
                                                               double lam0) {
  double delta = lon * kDegreesToRadians - lam0;
  if (delta > kPi || delta < -kPi) {
    delta = fmod(delta + kPi, kTwoPi);
    if (delta < 0.0) delta += kTwoPi;
    delta -= kPi;
  }
  return delta;
}

template <typename Parameters>
__device__ __forceinline__ double represented_longitude(
  double delta, const Parameters& p) {
  const double unwrapped = delta + p.lam0;
  double wrapped = unwrapped;
  if (wrapped > kPi || wrapped < -kPi) {
    wrapped -= kTwoPi * rint(wrapped / kTwoPi);
  }
  double lon = wrapped * kRadiansToDegrees;
  if (fabs(fabs(unwrapped) - kPi) <= 4.0 * DBL_EPSILON) {
    lon = copysign(180.0, unwrapped);
  }
  if (lon < p.forward_lon_min || lon > p.forward_lon_max) {
    const double midpoint =
        p.forward_lon_min + 0.5 * (p.forward_lon_max - p.forward_lon_min);
    lon += 360.0 * rint((midpoint - lon) / 360.0);
  }
  return lon;
}

__device__ __forceinline__ double snap_boundary(double value, double lower,
                                                 double upper) {
  if (value >= lower && value <= upper) return value;
  const double scale = fmax(1.0, fmax(fabs(lower), fabs(upper)));
  const double tolerance = 64.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ bool principal_angle(double* angle) {
  const double excess = fabs(*angle) - kPi;
  if (excess <= 0.0) return true;
  if (excess <= 16.0 * DBL_EPSILON * kPi) {
    *angle = copysign(kPi, *angle);
    return true;
  }
  return false;
}

}  // namespace

#include "repair/sterea.cuh"
#include "repair/wintri.cuh"

namespace {

template <uint32_t Method, uint32_t Direction, typename Parameters>
__global__ __launch_bounds__(kThreads) void repair_kernel(
    cugeo_proj_device_io io, Parameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;

  // Read both ordinates before either write so exact in-place layouts remain
  // safe. ABI validation rejects partial overlap before this launch.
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
    if constexpr (Method == kMethodSterea) {
      if constexpr (Direction == 1) {
        result = sterea_forward_row(first, second, parameters, &out_first,
                                    &out_second);
      } else {
        result = sterea_inverse_row(first, second, parameters, &out_first,
                                    &out_second);
      }
    } else {
      if constexpr (Direction == 1) {
        result = wintri_forward_row(first, second, parameters, &out_first,
                                    &out_second);
      } else {
        result = wintri_inverse_row<true>(first, second, parameters, &out_first,
                                          &out_second);
      }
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

__global__ __launch_bounds__(kThreads) void wintri_inverse_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count, WintriParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const double first = x[row];
  const double second = y[row];
  double longitude = NAN;
  double latitude = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    status = static_cast<uint8_t>(wintri_inverse_row<true, true>(
        first, second, parameters, &longitude, &latitude));
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    longitude = NAN;
    latitude = NAN;
  }
  out_x[row] = longitude;
  out_y[row] = latitude;
  status_out[row] = status;
}

template <uint32_t Method, uint32_t Direction, typename Parameters>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const Parameters& parameters, unsigned blocks,
                              cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  repair_kernel<Method, Direction>
      <<<blocks, kThreads, 0, stream>>>(io, parameters);
  return cugeo_proj_cuda_launch_result();
}

cudaError_t launch_sterea(cugeo_proj_device_io io,
                          const StereaParameters& parameters,
                          uint32_t variant, uint32_t direction, unsigned blocks,
                          cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (direction == 1) {
    return launch_projection<kMethodSterea, 1>(io, parameters, blocks, stream);
  }
  const bool exact_profile =
      variant == CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_WGS84 ||
      variant == CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_AMERSFOORT;
  const bool small_contiguous =
      io.x.count <= 32 && !io.has_input_validity &&
      !io.has_output_validity && io.x.stride_bytes == sizeof(double) &&
      io.y.stride_bytes == sizeof(double) &&
      io.out_x.stride_bytes == sizeof(double) &&
      io.out_y.stride_bytes == sizeof(double) &&
      io.status.stride_bytes == sizeof(uint8_t);
  if (io.x.count <= 32 && exact_profile && !small_contiguous) {
    const unsigned threads = static_cast<unsigned>(io.x.count);
    if (variant == CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_WGS84) {
      sterea_inverse_exact_small_descriptor_kernel<0>
          <<<1, threads, 0, stream>>>(io);
    } else {
      sterea_inverse_exact_small_descriptor_kernel<1>
          <<<1, threads, 0, stream>>>(io);
    }
    return cugeo_proj_cuda_launch_result();
  }
  if (small_contiguous) {
    if (variant == CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_WGS84 ||
        variant == CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_AMERSFOORT) {
      const auto* x = reinterpret_cast<const double*>(
          static_cast<const char*>(io.x.data) + io.x.offset_bytes);
      const auto* y = reinterpret_cast<const double*>(
          static_cast<const char*>(io.y.data) + io.y.offset_bytes);
      auto* out_x = reinterpret_cast<double*>(
          static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
      auto* out_y = reinterpret_cast<double*>(
          static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
      auto* status = io.status.data + io.status.offset_bytes;
      constexpr unsigned threads = 32;
      const unsigned exact_blocks = static_cast<unsigned>(
          io.x.count / threads + (io.x.count % threads != 0));
      if (variant == CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_WGS84) {
        sterea_inverse_exact_small_contiguous_kernel<0>
            <<<exact_blocks, threads, 0, stream>>>(x, y, out_x, out_y, status,
                                                   io.x.count);
      } else {
        sterea_inverse_exact_small_contiguous_kernel<1>
            <<<exact_blocks, threads, 0, stream>>>(x, y, out_x, out_y, status,
                                                   io.x.count);
      }
      return cugeo_proj_cuda_launch_result();
    }
  }
  return launch_projection<kMethodSterea, 2>(io, parameters, blocks, stream);
}

cudaError_t launch_wintri(cugeo_proj_device_io io,
                          const WintriParameters& parameters,
                          uint32_t direction, unsigned blocks,
                          cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (direction == 1) {
    return launch_projection<kMethodWintri, 1>(io, parameters, blocks, stream);
  }
  const bool contiguous =
      !io.has_input_validity && io.x.stride_bytes == sizeof(double) &&
      io.y.stride_bytes == sizeof(double) &&
      io.out_x.stride_bytes == sizeof(double) &&
      io.out_y.stride_bytes == sizeof(double) &&
      io.status.stride_bytes == sizeof(uint8_t) && parameters.lam0 == 0.0 &&
      parameters.forward_lon_min == -180.0 &&
      parameters.forward_lon_max == 180.0 &&
      parameters.forward_lat_min == -90.0 &&
      parameters.forward_lat_max == 90.0;
  if (contiguous) {
    const auto* x = reinterpret_cast<const double*>(
        static_cast<const char*>(io.x.data) + io.x.offset_bytes);
    const auto* y = reinterpret_cast<const double*>(
        static_cast<const char*>(io.y.data) + io.y.offset_bytes);
    auto* out_x = reinterpret_cast<double*>(
        static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
    auto* out_y = reinterpret_cast<double*>(
        static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
    auto* status = io.status.data + io.status.offset_bytes;
    constexpr double radius = 6371007.180918474;
    constexpr double projected_budget = 1.25e-7;
    constexpr double correction_budget = 2.5e-7;
    constexpr double y_limit = 0x1.3168055b04c55p+23;
    const bool canonical_common =
        parameters.a == radius && parameters.inverse_a == 1.0 / radius &&
        parameters.lam0 == 0.0 && parameters.x0 == 0.0 &&
        parameters.y0 == 0.0 && parameters.forward_lon_min == -180.0 &&
        parameters.forward_lon_max == 180.0 &&
        parameters.forward_lat_min == -90.0 &&
        parameters.forward_lat_max == 90.0 &&
        parameters.inverse_y_min == -y_limit &&
        parameters.inverse_y_max == y_limit &&
        parameters.projected_residual_budget == projected_budget &&
        parameters.geographic_correction_budget == correction_budget &&
        parameters.normalized_residual_budget ==
            0x1.6171e317677b9p-46 &&
        parameters.normalized_correction_budget ==
            0x1.6171e317677b9p-45 &&
        parameters.minimum_relative_determinant == 1.0e-14 &&
        parameters.series_alpha_squared == 1.0e-4 &&
        parameters.variant == 0.0;
    const bool canonical_lat1_zero =
        canonical_common && parameters.lat1 == 0.0 &&
        parameters.cos_lat1 == 1.0 &&
        parameters.inverse_x_min == -0x1.3168055b04c34p+24 &&
        parameters.inverse_x_max == 0x1.3168055b04c34p+24 &&
        parameters.maximum_x == kPi;
    constexpr double conventional_cos_lat1 = 0x1.45f306dc9c884p-1;
    const bool canonical_conventional =
        canonical_common &&
        parameters.lat1 == 0x1.c2e9b31023ac9p-1 &&
        parameters.cos_lat1 == conventional_cos_lat1 &&
        parameters.inverse_x_min == -0x1.f3d583b7a61e0p+23 &&
        parameters.inverse_x_max == 0x1.f3d583b7a61e0p+23 &&
        parameters.maximum_x ==
            0.5 * kPi * (1.0 + conventional_cos_lat1);
    if (io.x.count <= 32 &&
        (canonical_lat1_zero || canonical_conventional)) {
      if (canonical_lat1_zero) {
        wintri_inverse_small_contiguous_kernel<true><<<1, 32, 0, stream>>>(
            x, y, out_x, out_y, status, io.x.count);
      } else {
        wintri_inverse_small_contiguous_kernel<false><<<1, 32, 0, stream>>>(
            x, y, out_x, out_y, status, io.x.count);
      }
    } else {
      wintri_inverse_contiguous_kernel<<<blocks, kThreads, 0, stream>>>(
          x, y, out_x, out_y, status, io.x.count, parameters);
    }
    return cugeo_proj_cuda_launch_result();
  }
  return launch_projection<kMethodWintri, 2>(io, parameters, blocks, stream);
}

__host__ bool launch_geometry(cugeo_proj_device_io io, unsigned* blocks,
                              unsigned* validity_blocks) {
  const size_t block_count =
      io.x.count / kThreads + (io.x.count % kThreads != 0);
  if (block_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }
  *blocks = static_cast<unsigned>(block_count);
  *validity_blocks = 0;
  if (!io.has_output_validity) return true;
  if (io.x.count >
      std::numeric_limits<size_t>::max() - io.output_validity.bit_offset) {
    return false;
  }
  const size_t end_bit = io.output_validity.bit_offset + io.x.count;
  const size_t first_byte = io.output_validity.bit_offset / 8;
  const size_t last_byte = end_bit / 8 + (end_bit % 8 != 0);
  const size_t byte_count = last_byte - first_byte;
  const size_t validity_block_count =
      byte_count / kThreads + (byte_count % kThreads != 0);
  if (validity_block_count >
      static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }
  *validity_blocks = static_cast<unsigned>(validity_block_count);
  return true;
}

StereaParameters load_sterea(const cugeo_proj_cuda_plan& plan) {
  return StereaParameters{
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_SEMI_MAJOR_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_ECCENTRICITY],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_SCALE_FACTOR],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_CENTRAL_MERIDIAN_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_FALSE_EASTING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_FALSE_NORTHING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_GAUSS_MULTIPLIER],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_INVERSE_GAUSS_MULTIPLIER],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_NORMALIZED_GAUSS_RADIUS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_TWICE_NORMALIZED_GAUSS_RADIUS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_LOG_ORIGIN_CONSTANT],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_SINE_CONFORMAL_ORIGIN],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_COSINE_CONFORMAL_ORIGIN],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_FORWARD_LONGITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_FORWARD_LONGITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_FORWARD_LATITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_FORWARD_LATITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_INVERSE_X_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_INVERSE_X_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_INVERSE_Y_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_INVERSE_Y_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_MAXIMUM_PROJECTED_RADIUS_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_PROJECTED_RESIDUAL_BUDGET_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_GEOGRAPHIC_CORRECTION_BUDGET_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_OBLIQUE_STEREOGRAPHIC_ALGORITHM_VARIANT],
  };
}

WintriParameters load_wintri(const cugeo_proj_cuda_plan& plan) {
  return WintriParameters{
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_RADIUS_METRES],
      1.0 / plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_RADIUS_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_STANDARD_PARALLEL_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_COSINE_STANDARD_PARALLEL],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_CENTRAL_MERIDIAN_RADIANS],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_FALSE_EASTING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_FALSE_NORTHING_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_FORWARD_LONGITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_FORWARD_LONGITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_FORWARD_LATITUDE_MIN_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_FORWARD_LATITUDE_MAX_DEGREES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_INVERSE_X_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_INVERSE_X_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_INVERSE_Y_MIN_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_INVERSE_Y_MAX_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_PROJECTED_RESIDUAL_BUDGET_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_GEOGRAPHIC_CORRECTION_BUDGET_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_PROJECTED_RESIDUAL_BUDGET_METRES] /
          plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_RADIUS_METRES],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_GEOGRAPHIC_CORRECTION_BUDGET_METRES] /
          plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_RADIUS_METRES],
      0.5 * kPi *
          (1.0 + plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_COSINE_STANDARD_PARALLEL]),
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_MINIMUM_RELATIVE_DETERMINANT],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_SERIES_ALPHA_SQUARED],
      plan.parameters[CUGEO_PROJ_CUDA_SLOT_WINKEL_TRIPEL_ALGORITHM_VARIANT],
  };
}

}  // namespace

#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
extern "C" cudaError_t cugeo_proj_qualification_configure_repair(
    CugeoProjQualificationSolverRecord* records, uint32_t record_count,
    uint32_t forced_iteration_cap, cudaStream_t stream) {
  return cugeo_proj_qualification_configure_translation_unit(
      records, record_count, forced_iteration_cap, stream);
}
#endif

// Accepts a plan whose header, parameters and variant the oblique stereographic
// or Winkel tripel launch can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_repair(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr || plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2) ||
      (plan->method != kMethodSterea && plan->method != kMethodWintri)) {
    return cudaErrorInvalidValue;
  }
  if (plan->method == kMethodSterea) {
    const StereaParameters parameters = load_sterea(*plan);
    if (!valid_sterea_parameters(parameters)) return cudaErrorInvalidValue;
    if (plan->variant != CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_WGS84 &&
        plan->variant !=
            CUGEO_PROJ_CUDA_VARIANT_OBLIQUE_STEREOGRAPHIC_AMERSFOORT) {
      return cudaErrorInvalidValue;
    }
    return cudaSuccess;
  }
  return valid_wintri_parameters(load_wintri(*plan)) ? cudaSuccess
                                                     : cudaErrorInvalidValue;
}

extern "C" cudaError_t cugeo_proj_launch_repair(cugeo_proj_device_io io,
                                              const cugeo_proj_cuda_plan* plan,
                                              cudaStream_t stream) {
  unsigned blocks;
  unsigned validity_blocks;
  if (!launch_geometry(io, &blocks, &validity_blocks)) {
    return cudaErrorInvalidConfiguration;
  }

  cudaError_t result;
  if (plan->method == kMethodSterea) {
    const StereaParameters parameters = load_sterea(*plan);
    if (io.x.count == 0) return cudaSuccess;
    result = launch_sterea(io, parameters, plan->variant, plan->direction,
                           blocks, stream);
  } else {
    const WintriParameters parameters = load_wintri(*plan);
    if (io.x.count == 0) return cudaSuccess;
    result = launch_wintri(io, parameters, plan->direction, blocks, stream);
  }
  if (result != cudaSuccess) return result;

  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
