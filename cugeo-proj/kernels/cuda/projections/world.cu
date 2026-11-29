// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 Equal Earth, Mollweide, Eckert IV, Eckert VI, and Natural
// Earth kernels.
//
// The projection formulas are the published definitions (Snyder, Map
// Projections: A Working Manual, for Mollweide and Eckert; the authors'
// polynomial equations for Equal Earth and Natural Earth). Apart from the Eckert IV
// seed in world/solvers.cuh, no PROJ code is used. Prepared parameters, strided buffers, validity, row-status, strict
// outline, in-place, caller-stream, and residual contracts are cugeo-proj's.

#include "../common/runtime.cuh"
#include "../common/qualification_telemetry.cuh"

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kRadiansToDegrees = 180.0 / kPi;
constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
// Residual of mathematical sqrt(2) after kSqrt2 is rounded to binary64.
// Retaining this low part matters when a polar northing is within one ULP of
// the public endpoint: the high-part product residual has the opposite sign.
constexpr double kSqrt2Low = -9.667293313452913e-17;
constexpr double kSqrt3 = 1.732050807568877293527446341505872367;
constexpr double kSqrt3Over2 = 0.5 * kSqrt3;
constexpr double kTwoOverSqrt3 = 2.0 / kSqrt3;
constexpr double kEqualEarthThetaLimit = kPi / 3.0;
// The direct-q inverse remains below the one-micrometre contract through the
// registered timed edge at 89.999 degrees. Reserve the cancellation-free
// deficit equation for the still smaller cap covered by qualification.
constexpr double kEqualEarthDeficitThreshold = 1.04719755095;
constexpr double kEqualEarthA1 = 1.340264;
constexpr double kEqualEarthA2 = -0.081106;
constexpr double kEqualEarthA3 = 0.000893;
constexpr double kEqualEarthA4 = 0.003796;
constexpr double kMollweideX = 2.0 * kSqrt2 / kPi;
constexpr double kMollweideXLimit = 2.0 * kSqrt2;
// Use cancellation-free polar identities once normalized northing is this
// close to its endpoint.  This corresponds to a much wider cap than the
// ill-conditioned rows and keeps the ordinary inverse on its shorter lane.
constexpr double kMollweideInverseDeficitThreshold = 1.4105;
constexpr double kEckert4X = 0.42223820031577120149;
constexpr double kEckert4Y = 1.32650042817700232218;
constexpr double kEckert4P = 2.0 + kHalfPi;
// Normalized northing at the 89.5-degree inverse conditioning crossover.
constexpr double kEckert4InversePolarYThreshold = 1.326410942315818;
// Conservative enclosure of the selected bounded solver's 2-to-3 correction
// transition at about 88.239 degrees. Only this transition crosses the
// one-micrometre public forward-residual budget below the polar cap.
constexpr double kEckert4InverseCorrectionLower = 88.225 * kDegreesToRadians;
constexpr double kEckert4InverseCorrectionUpper = 88.23907 * kDegreesToRadians;
// The local Newton error expansion bounds the selected two-step terminal
// theta error to [-1.287e-13, -1.024e-13] radians across this interval. Its
// midpoint leaves at least a full order of magnitude below the residual
// budget at both interval endpoints and the measured interior maximum.
constexpr double kEckert4InverseTwoStepTerminalError = -1.16e-13;
// Derived as 1/sqrt(2+pi) and 2/sqrt(2+pi). Fused decimal approximations can
// differ from these binary64 values enough to cause metre-scale error, so the
// native implementation uses the defining constants.
constexpr double kEckert6X = 0.4410127717245515;
constexpr double kEckert6Y = 0.882025543449103;
constexpr double kEckert6P = 1.0 + kHalfPi;
constexpr unsigned kThreads = 256;
#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
constexpr uint32_t kTelemetryEqualEarthThetaInverse = 0;
constexpr uint32_t kTelemetryWorldAuthalicLatitudeInverse = 1;
constexpr uint32_t kTelemetryWorldAuthalicPolarInverse = 2;
constexpr uint32_t kTelemetryMollweideAngleForward = 3;
constexpr uint32_t kTelemetryEckert4ThetaForward = 4;
constexpr uint32_t kTelemetryEckert6ThetaForward = 5;
constexpr uint32_t kTelemetryNaturalLatitudeInverse = 6;
#endif

// Private CUDA method IDs follow the projection-family order in
// registry/operations.json. Equal Earth is EPSG method 1078; the remaining
// methods are selected by their PROJ names because the reviewed profiles do
// not claim EPSG method identifiers.
constexpr uint32_t kCudaEqualEarth = 14;
constexpr uint32_t kCudaMollweide = 15;
constexpr uint32_t kCudaEckert4 = 16;
constexpr uint32_t kCudaEckert6 = 17;
constexpr uint32_t kCudaNaturalEarth = 19;

// cugeo_proj_cuda_plan::parameters layout version 2 for methods 14--17 and 19:
//
//   0  a                         selected spherical/semi-major radius, metres
//   1  e                         eccentricity; zero for spherical methods
//   2  es                        eccentricity squared; zero for sphere
//   3  qp                        authalic q at pole; two for sphere sentinel
//   4  rqda                      authalic-radius ratio; one for sphere sentinel
//   5  lam0                      central meridian, radians
//   6  x0                        false easting, metres
//   7  y0                        false northing, metres
//   8  forward_lon_min           input longitude lower bound, degrees
//   9  forward_lon_max           input longitude upper bound, degrees
//  10  forward_lat_min           input latitude lower bound, degrees
//  11  forward_lat_max           input latitude upper bound, degrees
//  12  inverse_x_min             selected input easting lower bound, metres
//  13  inverse_x_max             selected input easting upper bound, metres
//  14  inverse_y_min             selected input northing lower bound, metres
//  15  inverse_y_max             selected input northing upper bound, metres
//
// Axis and unit normalization are separate prepared stages. The spherical
// methods require setup to select their effective radius explicitly; they do
// not accept or silently discard ellipsoid flattening in this kernel.
struct WorldParameters {
  double a;
  double e;
  double es;
  double qp;
  double rqda;
  double lam0;
  double x0;
  double y0;
  double inverse_a;
  double forward_lon_min;
  double forward_lon_max;
  double forward_lat_min;
  double forward_lat_max;
  double inverse_x_min;
  double inverse_x_max;
  double inverse_y_min;
  double inverse_y_max;
};

struct MollweideExactParameters {
  double a;
  double inverse_a;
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

__host__ bool valid_parameters(const WorldParameters& p, uint32_t method) {
  if (!finite(p.a) || p.a <= 0.0 || !finite(p.lam0) || !finite(p.x0) ||
      !finite(p.y0) ||
      !ordered_finite(p.forward_lon_min, p.forward_lon_max) ||
      !ordered_finite(p.forward_lat_min, p.forward_lat_max) ||
      !ordered_finite(p.inverse_x_min, p.inverse_x_max) ||
      !ordered_finite(p.inverse_y_min, p.inverse_y_max) ||
      p.forward_lon_max - p.forward_lon_min > 360.0 + 64.0 * DBL_EPSILON ||
      p.forward_lat_min < -90.0 || p.forward_lat_max > 90.0) {
    return false;
  }

  switch (method) {
    case kCudaEqualEarth: {
      if (!finite(p.e) || !finite(p.es) || !finite(p.qp) ||
          !finite(p.rqda) || p.e < 0.0 || p.e >= 1.0 || p.es < 0.0 ||
          p.es >= 1.0 || p.qp <= 0.0 || p.rqda <= 0.0) {
        return false;
      }
      const double es_tolerance =
          64.0 * DBL_EPSILON * fmax(1.0, fabs(p.es));
      if (fabs(p.es - p.e * p.e) > es_tolerance) return false;
      const double expected_qp =
          p.e == 0.0
              ? 2.0
              : 1.0 + (1.0 - p.es) * atanh(p.e) / p.e;
      const double expected_rqda = sqrt(0.5 * expected_qp);
      return fabs(p.qp - expected_qp) <=
                 64.0 * DBL_EPSILON * expected_qp &&
             fabs(p.rqda - expected_rqda) <=
                 64.0 * DBL_EPSILON * expected_rqda;
    }
    case kCudaMollweide:
    case kCudaEckert4:
    case kCudaEckert6:
    case kCudaNaturalEarth:
      // These profiles use an explicitly selected spherical radius in `a`.
      // Requiring canonical sphere sentinels prevents a caller from passing
      // ellipsoid geometry which the projection formulas would discard.
      return p.e == 0.0 && p.es == 0.0 && p.qp == 2.0 && p.rqda == 1.0;
    default:
      return false;
  }
}

__device__ __forceinline__ bool geographic_domain(
    double lon, double lat, const WorldParameters& p) {
  return lon >= p.forward_lon_min && lon <= p.forward_lon_max &&
         lat >= p.forward_lat_min && lat <= p.forward_lat_max;
}

__device__ __forceinline__ bool selected_projected_domain(
    double x, double y, const WorldParameters& p) {
  return x >= p.inverse_x_min && x <= p.inverse_x_max &&
         y >= p.inverse_y_min && y <= p.inverse_y_max;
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

__device__ __forceinline__ double represented_longitude(
    double lam, const WorldParameters& p) {
  const double unwrapped = lam + p.lam0;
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

__device__ __forceinline__ double snap_geographic_boundary(
    double value, double lower, double upper) {
  if (value >= lower && value <= upper) return value;
  const double scale = fmax(1.0, fmax(fabs(lower), fabs(upper)));
  const double tolerance = 64.0 * DBL_EPSILON * scale;
  if (value < lower && lower - value <= tolerance) return lower;
  if (value > upper && value - upper <= tolerance) return upper;
  return value;
}

__device__ __forceinline__ double residual_tolerance(double rhs) {
  return 32.0 * DBL_EPSILON * (1.0 + fabs(rhs));
}

__host__ __device__ __forceinline__ double equal_earth_polynomial(
    double theta) {
  const double t2 = theta * theta;
  const double t6 = t2 * t2 * t2;
  return theta *
         fma(t6, fma(kEqualEarthA4, t2, kEqualEarthA3),
             fma(kEqualEarthA2, t2, kEqualEarthA1));
}

__host__ __device__ __forceinline__ double equal_earth_derivative(
    double theta) {
  const double t2 = theta * theta;
  const double t6 = t2 * t2 * t2;
  return fma(t6, fma(9.0 * kEqualEarthA4, t2,
                     7.0 * kEqualEarthA3),
             fma(3.0 * kEqualEarthA2, t2, kEqualEarthA1));
}

}  // namespace

#include "world/solvers.cuh"
#include "world/rows.cuh"

namespace {

template <uint32_t Method, uint32_t Direction, bool CanonicalGeographic>
__global__ __launch_bounds__(kThreads) void world_kernel(
    cugeo_proj_device_io io, WorldParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;

  // Load both ordinates before either output write so exact in-place x/y
  // layouts are safe. Partial overlap is rejected by the ABI validation layer.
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
      result = forward_row<Method, CanonicalGeographic>(
          first, second, parameters, &out_first, &out_second);
    } else {
      result = inverse_row<Method, CanonicalGeographic>(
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

// The public validation layer has already proven bounds and overlap before
// dispatch. This common no-validity SoA shape removes dynamic byte strides
// from the hot loop while preserving the same status and exact-in-place rules.
template <uint32_t Method, uint32_t Direction, bool CanonicalGeographic>
__global__ __launch_bounds__(kThreads) void world_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count, WorldParameters parameters) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  const double first = x[row];
  const double second = y[row];
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    RowResult result;
    if constexpr (Direction == 1) {
      result = forward_row<Method, CanonicalGeographic>(
          first, second, parameters, &out_first, &out_second);
    } else {
      result = inverse_row<Method, CanonicalGeographic>(
          first, second, parameters, &out_first, &out_second);
    }
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  out_x[row] = out_first;
  out_y[row] = out_second;
  status_out[row] = status;
}

// The registered Mollweide sphere is the only supported setup for this
// method. Keep its small contiguous inverse launch payload to the two values
// that the exact row implementation actually needs, while reconstructing the
// same WorldParameters contract for the shared, qualified row mathematics.
__global__ __launch_bounds__(kThreads) void mollweide_exact_inverse_contiguous_kernel(
    const double* x, const double* y, double* out_x, double* out_y,
    uint8_t* status_out, size_t count, MollweideExactParameters exact) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;

  const WorldParameters parameters{
      exact.a,
      0.0,
      0.0,
      2.0,
      1.0,
      0.0,
      0.0,
      0.0,
      exact.inverse_a,
      -180.0,
      180.0,
      -90.0,
      90.0,
      -exact.a * kMollweideXLimit,
      exact.a * kMollweideXLimit,
      -exact.a * kSqrt2,
      exact.a * kSqrt2,
  };
  const double first = x[row];
  const double second = y[row];
  double out_first = NAN;
  double out_second = NAN;
  uint8_t status;
  if (!isfinite(first) || !isfinite(second)) {
    status = CUGEO_PROJ_ROW_INVALID_INPUT;
  } else {
    const RowResult result = inverse_row<kCudaMollweide, true>(
        first, second, parameters, &out_first, &out_second);
    status = static_cast<uint8_t>(result);
  }
  if (status != CUGEO_PROJ_ROW_OK) {
    out_first = NAN;
    out_second = NAN;
  }
  out_x[row] = out_first;
  out_y[row] = out_second;
  status_out[row] = status;
}

__global__ __launch_bounds__(32, 1) void mollweide_exact_inverse_descriptor_kernel(
    cugeo_proj_device_io io, MollweideExactParameters exact) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const WorldParameters parameters{
      exact.a, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, exact.inverse_a,
      -180.0, 180.0, -90.0, 90.0, -exact.a * kMollweideXLimit,
      exact.a * kMollweideXLimit, -exact.a * kSqrt2, exact.a * kSqrt2,
  };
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
    status = static_cast<uint8_t>(inverse_row<kCudaMollweide, true>(
        first, second, parameters, &out_first, &out_second));
  }
  if (status != CUGEO_PROJ_ROW_OK) out_first = out_second = NAN;
  cugeo_proj_store64(io.out_x, row, out_first);
  cugeo_proj_store64(io.out_y, row, out_second);
  cugeo_proj_status_at(io.status, row, status);
}

__host__ bool contiguous_no_validity(const cugeo_proj_device_io& io) {
  return !io.has_input_validity && !io.has_output_validity &&
         io.x.stride_bytes == sizeof(double) &&
         io.y.stride_bytes == sizeof(double) &&
         io.out_x.stride_bytes == sizeof(double) &&
         io.out_y.stride_bytes == sizeof(double) &&
         io.status.stride_bytes == sizeof(uint8_t);
}

cudaError_t launch_exact_registered_mollweide_inverse(
    cugeo_proj_device_io io, const WorldParameters& parameters,
    cudaStream_t stream) {
  const auto* x = reinterpret_cast<const double*>(
      static_cast<const char*>(io.x.data) + io.x.offset_bytes);
  const auto* y = reinterpret_cast<const double*>(
      static_cast<const char*>(io.y.data) + io.y.offset_bytes);
  auto* out_x = reinterpret_cast<double*>(
      static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
  auto* out_y = reinterpret_cast<double*>(
      static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
  auto* status = io.status.data + io.status.offset_bytes;
  const MollweideExactParameters exact{parameters.a, parameters.inverse_a};
  const unsigned blocks = static_cast<unsigned>(io.x.count / 32 +
                                                 (io.x.count % 32 != 0));
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  if (contiguous_no_validity(io)) {
    mollweide_exact_inverse_contiguous_kernel<<<blocks, 32, 0, stream>>>(
        x, y, out_x, out_y, status, io.x.count, exact);
  } else {
    mollweide_exact_inverse_descriptor_kernel<<<blocks, 32, 0, stream>>>(io,
                                                                          exact);
  }
  return cugeo_proj_cuda_launch_result();
}

template <uint32_t Method, uint32_t Direction,
          bool CanonicalGeographic = false>
cudaError_t launch_projection(cugeo_proj_device_io io,
                              const WorldParameters& parameters,
                              unsigned blocks, cudaStream_t stream) {
  CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
  // Small Mollweide batches and branch-heavy Eckert IV inverses need enough
  // blocks to occupy the device while their transcendental work is in flight.
  // One-warp blocks remove the severe underfill at 256--4096 rows; larger
  // batches retain the common 256-thread geometry.
  unsigned threads = kThreads;
  if constexpr (Method == kCudaMollweide) {
    if (io.x.count <= 4096) threads = 32;
  } else if constexpr (Method == kCudaEckert4 && Direction == 2) {
    if (io.x.count <= 4096) threads = 32;
  }
  if (threads != kThreads) {
    blocks = static_cast<unsigned>(io.x.count / threads +
                                   (io.x.count % threads != 0));
  }
  if (contiguous_no_validity(io)) {
    const auto* x = reinterpret_cast<const double*>(
        static_cast<const char*>(io.x.data) + io.x.offset_bytes);
    const auto* y = reinterpret_cast<const double*>(
        static_cast<const char*>(io.y.data) + io.y.offset_bytes);
    auto* out_x = reinterpret_cast<double*>(
        static_cast<char*>(io.out_x.data) + io.out_x.offset_bytes);
    auto* out_y = reinterpret_cast<double*>(
        static_cast<char*>(io.out_y.data) + io.out_y.offset_bytes);
    auto* status = io.status.data + io.status.offset_bytes;
    world_contiguous_kernel<Method, Direction, CanonicalGeographic>
        <<<blocks, threads, 0, stream>>>(x, y, out_x, out_y, status,
                                         io.x.count, parameters);
    return cugeo_proj_cuda_launch_result();
  }
  world_kernel<Method, Direction, CanonicalGeographic>
      <<<blocks, threads, 0, stream>>>(io, parameters);
  return cugeo_proj_cuda_launch_result();
}

template <uint32_t Method>
cudaError_t launch_forward(cugeo_proj_device_io io,
                           const WorldParameters& parameters,
                           bool canonical_geographic, unsigned blocks,
                           cudaStream_t stream) {
  if (canonical_geographic) {
    return launch_projection<Method, 1, true>(io, parameters, blocks, stream);
  }
  return launch_projection<Method, 1, false>(io, parameters, blocks, stream);
}

template <uint32_t Method>
cudaError_t launch_inverse(cugeo_proj_device_io io,
                           const WorldParameters& parameters,
                           bool canonical_geographic, unsigned blocks,
                           cudaStream_t stream) {
  if (canonical_geographic) {
    return launch_projection<Method, 2, true>(io, parameters, blocks, stream);
  }
  return launch_projection<Method, 2, false>(io, parameters, blocks, stream);
}

__host__ bool canonical_geographic_bounds(const WorldParameters& p) {
  return p.lam0 == 0.0 && p.forward_lon_min == -180.0 &&
         p.forward_lon_max == 180.0 && p.forward_lat_min == -90.0 &&
         p.forward_lat_max == 90.0;
}

__host__ bool canonical_full_world(const WorldParameters& p,
                                   uint32_t method) {
  if (!canonical_geographic_bounds(p)) return false;
  double x_limit;
  double y_limit;
  switch (method) {
    case kCudaEqualEarth:
      y_limit = p.rqda * equal_earth_polynomial(kEqualEarthThetaLimit);
      x_limit = kPi * p.rqda * kTwoOverSqrt3 /
                equal_earth_derivative(0.0);
      break;
    case kCudaMollweide:
      y_limit = kSqrt2;
      x_limit = kPi * kMollweideX;
      break;
    case kCudaEckert4:
      y_limit = kEckert4Y;
      x_limit = 2.0 * kPi * kEckert4X;
      break;
    case kCudaEckert6:
      y_limit = kEckert6Y * kHalfPi;
      x_limit = 2.0 * kPi * kEckert6X;
      break;
    case kCudaNaturalEarth:
      y_limit = natural_y(kHalfPi);
      x_limit = kPi * natural_x_scale(0.0);
      break;
    default:
      return false;
  }
  // A selected inverse rectangle which encloses the mathematical outline
  // imposes no additional row restriction.  The per-method strict outline
  // still rejects every coordinate outside the projection itself.
  return p.inverse_x_min <= fma(-p.a, x_limit, p.x0) &&
         p.inverse_x_max >= fma(p.a, x_limit, p.x0) &&
         p.inverse_y_min <= fma(-p.a, y_limit, p.y0) &&
         p.inverse_y_max >= fma(p.a, y_limit, p.y0);
}

cudaError_t launch_selected(cugeo_proj_device_io io,
                            const WorldParameters& parameters,
                            uint32_t method, uint32_t variant,
                            uint32_t direction,
                            unsigned blocks, cudaStream_t stream) {
  if (direction == 1) {
    const bool canonical_geographic =
        canonical_geographic_bounds(parameters);
    switch (method) {
      case kCudaEqualEarth:
        return launch_forward<kCudaEqualEarth>(io, parameters,
                                                canonical_geographic, blocks,
                                                stream);
      case kCudaMollweide:
        return launch_forward<kCudaMollweide>(io, parameters,
                                              canonical_geographic, blocks,
                                              stream);
      case kCudaEckert4:
        return launch_forward<kCudaEckert4>(io, parameters,
                                            canonical_geographic, blocks,
                                            stream);
      case kCudaEckert6:
        return launch_forward<kCudaEckert6>(io, parameters,
                                            canonical_geographic, blocks,
                                            stream);
      case kCudaNaturalEarth:
        return launch_forward<kCudaNaturalEarth>(io, parameters,
                                                  canonical_geographic,
                                                  blocks, stream);
      default:
        return cudaErrorInvalidValue;
    }
  }

  const bool canonical_geographic =
      canonical_full_world(parameters, method);
  switch (method) {
    case kCudaEqualEarth:
      return launch_inverse<kCudaEqualEarth>(io, parameters,
                                              canonical_geographic, blocks,
                                              stream);
    case kCudaMollweide:
      if (io.x.count <= 32 &&
          variant ==
              CUGEO_PROJ_CUDA_VARIANT_MOLLWEIDE_PROFILE_REGISTERED_AUTHALIC_SPHERE) {
        return launch_exact_registered_mollweide_inverse(io, parameters,
                                                          stream);
      }
      return launch_inverse<kCudaMollweide>(io, parameters,
                                            canonical_geographic, blocks,
                                            stream);
    case kCudaEckert4:
      return launch_inverse<kCudaEckert4>(io, parameters,
                                          canonical_geographic, blocks,
                                          stream);
    case kCudaEckert6:
      return launch_inverse<kCudaEckert6>(io, parameters,
                                          canonical_geographic, blocks,
                                          stream);
    case kCudaNaturalEarth:
      return launch_inverse<kCudaNaturalEarth>(io, parameters,
                                                canonical_geographic, blocks,
                                                stream);
    default:
      return cudaErrorInvalidValue;
  }
}

WorldParameters load_parameters(const cugeo_proj_cuda_plan& plan) {
  const double* values = plan.parameters;
  return WorldParameters{
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_SEMI_MAJOR_OR_RADIUS_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_ECCENTRICITY],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_ECCENTRICITY_SQUARED],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_AUTHALIC_Q_AT_POLE],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_AUTHALIC_RADIUS_RATIO],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_CENTRAL_MERIDIAN_RADIANS],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_FALSE_EASTING_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_FALSE_NORTHING_METRES],
      1.0 / values[CUGEO_PROJ_CUDA_SLOT_WORLD_SEMI_MAJOR_OR_RADIUS_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_FORWARD_LONGITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_FORWARD_LONGITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_FORWARD_LATITUDE_MIN_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_FORWARD_LATITUDE_MAX_DEGREES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_INVERSE_X_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_INVERSE_X_MAX_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_INVERSE_Y_MIN_METRES],
      values[CUGEO_PROJ_CUDA_SLOT_WORLD_INVERSE_Y_MAX_METRES],
  };
}

}  // namespace

#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY
extern "C" cudaError_t cugeo_proj_qualification_configure_world(
    CugeoProjQualificationSolverRecord* records, uint32_t record_count,
    uint32_t forced_iteration_cap, cudaStream_t stream) {
  return cugeo_proj_qualification_configure_translation_unit(
      records, record_count, forced_iteration_cap, stream);
}
#endif

// Accepts a plan whose header, parameters and variant the world launch
// can run; returns cudaErrorInvalidValue otherwise.
extern "C" cudaError_t cugeo_proj_validate_world(const cugeo_proj_cuda_plan* plan) {
  if (plan == nullptr || plan->argument_layout_version != CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION ||
      (plan->direction != 1 && plan->direction != 2)) {
    return cudaErrorInvalidValue;
  }

  const WorldParameters parameters = load_parameters(*plan);
  if (!valid_parameters(parameters, plan->method)) {
    return cudaErrorInvalidValue;
  }
  if ((plan->method == kCudaMollweide &&
       plan->variant != CUGEO_PROJ_CUDA_VARIANT_MOLLWEIDE_PROFILE_GENERIC &&
       plan->variant !=
           CUGEO_PROJ_CUDA_VARIANT_MOLLWEIDE_PROFILE_REGISTERED_AUTHALIC_SPHERE) ||
      (plan->method != kCudaMollweide &&
       plan->variant != CUGEO_PROJ_CUDA_VARIANT_MOLLWEIDE_PROFILE_GENERIC)) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

extern "C" cudaError_t cugeo_proj_launch_world(cugeo_proj_device_io io,
                                             const cugeo_proj_cuda_plan* plan,
                                             cudaStream_t stream) {
  const WorldParameters parameters = load_parameters(*plan);
  if (io.x.count == 0) return cudaSuccess;

  const size_t block_count =
      io.x.count / kThreads + (io.x.count % kThreads != 0);
  if (block_count > static_cast<size_t>(INT_MAX)) {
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
    if (validity_block_count > static_cast<size_t>(INT_MAX)) {
      return cudaErrorInvalidConfiguration;
    }
    validity_blocks = static_cast<unsigned>(validity_block_count);
  }

  cudaError_t result = launch_selected(io, parameters, plan->method,
                                       plan->variant, plan->direction, blocks,
                                       stream);
  if (result != cudaSuccess) return result;

  if (io.has_output_validity) {
    CUGEO_PROJ_CUDA_RETURN_IF_LAUNCH_BLOCKED();
    cugeo_proj_validity_kernel<<<validity_blocks, kThreads, 0, stream>>>(io);
    result = cugeo_proj_cuda_launch_result();
  }
  return result;
}
