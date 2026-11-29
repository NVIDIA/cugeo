// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host plan construction and host plan and IO validation for the native fp64
// geographic-domain Helmert coordinate operation.
//
// Geodetic/ECEF conversion and the first-order Helmert matrix follow the
// corresponding EPSG methods and conventions.
//
// Modified for explicit EPSG method identity, Position Vector and Coordinate
// Frame conventions, static and coordinate-epoch rate evaluation, forward and
// inverse operation direction, mandatory height, optional per-row epoch,
// strided buffers, validity, bounded row domains and statuses,
// exact in-place execution, and caller-owned streams. Licensed under
// Apache-2.0; integration must retain the repository THIRD_PARTY_NOTICES entry.
// No PROJ source was copied. PROJ is used only as the independent test oracle.

#include "helmert_plan.cuh"
#include "../common/abi_validation.cuh"
#include "../common/launch_safety.cuh"

#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

extern "C" cugeo_proj_error_code cugeo_proj_helmert_plan_from_profile_v1_impl(
    const cugeo_proj_helmert_profile_options_v1*, cugeo_proj_helmert_plan_v1*,
    cugeo_proj_error*);

namespace {

constexpr uint32_t kArgumentLayoutVersion = 1;

using cugeo_proj_abi::bitmap_ok;
using cugeo_proj_abi::bitmap_span;
using cugeo_proj_abi::buffer_span;
using cugeo_proj_abi::ByteSpan;
using cugeo_proj_abi::may_overlap;
using cugeo_proj_abi::pointer_in_context;
using cugeo_proj_abi::same_layout;
using cugeo_proj_abi::spans_overlap;
using cugeo_proj_abi::status_ok;
using cugeo_proj_abi::status_span;

__host__ inline bool host_finite(double value) { return std::isfinite(value); }

__host__ inline bool ordered_finite(double lower, double upper) {
  return host_finite(lower) && host_finite(upper) && lower <= upper;
}

__host__ bool static_position_vector_method(uint32_t method) {
  return method == 9606 || method == 1033;
}

__host__ bool static_coordinate_frame_method(uint32_t method) {
  return method == 9607 || method == 1032;
}

__host__ bool dynamic_position_vector_method(uint32_t method) {
  return method == 1053 || method == 1054;
}

__host__ bool dynamic_coordinate_frame_method(uint32_t method) {
  return method == 1056 || method == 1057;
}

__host__ bool method_matches_convention(const cugeo_proj_helmert_plan_v1& p) {
  if (p.convention == CUGEO_PROJ_HELMERT_POSITION_VECTOR_V1) {
    return static_position_vector_method(p.method_code) ||
           dynamic_position_vector_method(p.method_code);
  }
  if (p.convention == CUGEO_PROJ_HELMERT_COORDINATE_FRAME_V1) {
    return static_coordinate_frame_method(p.method_code) ||
           dynamic_coordinate_frame_method(p.method_code);
  }
  return false;
}

__host__ bool method_matches_epoch_mode(const cugeo_proj_helmert_plan_v1& p) {
  const bool is_static = static_position_vector_method(p.method_code) ||
                         static_coordinate_frame_method(p.method_code);
  if (is_static) return p.epoch_mode == CUGEO_PROJ_HELMERT_STATIC_V1;
  return p.epoch_mode == CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1 ||
         p.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1;
}

__host__ bool all_parameter_values_finite(const cugeo_proj_helmert_plan_v1& p) {
  const double values[] = {
      p.source_semi_major_metres,
      p.source_eccentricity_squared,
      p.target_semi_major_metres,
      p.target_eccentricity_squared,
      p.tx_metres,
      p.ty_metres,
      p.tz_metres,
      p.rx_arcseconds,
      p.ry_arcseconds,
      p.rz_arcseconds,
      p.scale_difference_ppm,
      p.dtx_metres_per_year,
      p.dty_metres_per_year,
      p.dtz_metres_per_year,
      p.drx_arcseconds_per_year,
      p.dry_arcseconds_per_year,
      p.drz_arcseconds_per_year,
      p.dscale_ppm_per_year,
      p.reference_epoch_year,
      p.coordinate_epoch_year,
      p.maximum_absolute_epoch_delta_years,
  };
  for (double value : values) {
    if (!host_finite(value)) return false;
  }
  return true;
}

__host__ bool host_effective_parameters_valid(
    const cugeo_proj_helmert_plan_v1& p, double dt) {
  const double effective[] = {
      std::fma(p.dtx_metres_per_year, dt, p.tx_metres),
      std::fma(p.dty_metres_per_year, dt, p.ty_metres),
      std::fma(p.dtz_metres_per_year, dt, p.tz_metres),
      std::fma(p.drx_arcseconds_per_year, dt, p.rx_arcseconds) *
          kArcsecondsToRadians,
      std::fma(p.dry_arcseconds_per_year, dt, p.ry_arcseconds) *
          kArcsecondsToRadians,
      std::fma(p.drz_arcseconds_per_year, dt, p.rz_arcseconds) *
          kArcsecondsToRadians,
      std::fma(std::fma(p.dscale_ppm_per_year, dt,
                        p.scale_difference_ppm),
               kPpmToFactor, 1.0),
  };
  for (double value : effective) {
    if (!host_finite(value)) return false;
  }
  return std::abs(effective[3]) <= kMaximumSmallAngleRadians &&
         std::abs(effective[4]) <= kMaximumSmallAngleRadians &&
         std::abs(effective[5]) <= kMaximumSmallAngleRadians &&
         effective[6] >= kMinimumScaleFactor &&
         effective[6] <= kMaximumScaleFactor;
}

__host__ bool valid_buffer(const cugeo_proj_buffer& b, size_t count) {
  if (b.abi_size != sizeof(cugeo_proj_buffer) || b.reserved != 0 ||
      b.count != count ||
      b.stride_bytes < sizeof(double) ||
      b.offset_bytes % alignof(double) != 0 ||
      b.stride_bytes % alignof(double) != 0) {
    return false;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(b.data);
  if (b.extent_bytes > UINTPTR_MAX - base) return false;
  if (count == 0) return b.offset_bytes <= b.extent_bytes;
  if (b.data == nullptr) return false;
  if (count - 1 > (SIZE_MAX - b.offset_bytes) / b.stride_bytes) return false;
  const size_t last = b.offset_bytes + (count - 1) * b.stride_bytes;
  return last <= b.extent_bytes && sizeof(double) <= b.extent_bytes - last;
}

__host__ bool valid_overlap(const cugeo_proj_helmert_plan_v1& p,
                            const cugeo_proj_helmert_io_v1& io) {
  const size_t count = io.longitude.count;
  const cugeo_proj_buffer* inputs[] = {&io.longitude, &io.latitude, &io.height,
                                    &io.epoch};
  const cugeo_proj_buffer* outputs[] = {&io.out_longitude, &io.out_latitude,
                                     &io.out_height, &io.out_epoch};
  const size_t numeric_fields =
      p.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1 ? 4 : 3;
  bool all_exact = true;
  bool any_exact = false;
  for (size_t i = 0; i < numeric_fields; ++i) {
    const bool exact = same_layout(*inputs[i], *outputs[i]);
    all_exact &= exact;
    any_exact |= exact;
    for (size_t j = 0; j < numeric_fields; ++j) {
      if (may_overlap(*inputs[i], *outputs[j], count) &&
          !(i == j && exact)) {
        return false;
      }
      if (i < j && may_overlap(*outputs[i], *outputs[j], count)) return false;
    }
  }
  if (any_exact != all_exact) return false;

  const ByteSpan status = status_span(io.status, count);
  for (size_t i = 0; i < numeric_fields; ++i) {
    if (spans_overlap(status, buffer_span(*inputs[i], count)) ||
        spans_overlap(status, buffer_span(*outputs[i], count))) {
      return false;
    }
  }
  const ByteSpan input_validity =
      io.has_input_validity ? bitmap_span(&io.input_validity, count)
                            : ByteSpan{0, 0, false};
  const ByteSpan output_validity =
      io.has_output_validity ? bitmap_span(&io.output_validity, count)
                             : ByteSpan{0, 0, false};
  for (ByteSpan validity : {input_validity, output_validity}) {
    if (spans_overlap(validity, status)) return false;
    for (size_t i = 0; i < numeric_fields; ++i) {
      if (spans_overlap(validity, buffer_span(*inputs[i], count)) ||
          spans_overlap(validity, buffer_span(*outputs[i], count))) {
        return false;
      }
    }
  }
  if (spans_overlap(input_validity, output_validity)) {
    const bool exact = io.input_validity.data == io.output_validity.data &&
                       io.input_validity.bit_offset ==
                           io.output_validity.bit_offset;
    if (!exact) return false;
  }
  return true;
}

double eccentricity_squared(double inverse_flattening) {
  const double flattening = 1.0 / inverse_flattening;
  return flattening * (2.0 - flattening);
}

void initialize_common_plan(cugeo_proj_helmert_plan_v1* plan) {
  *plan = {};
  plan->argument_layout_version = CUGEO_PROJ_HELMERT_ARGUMENT_LAYOUT_VERSION;
  plan->coordinate_angular_unit = CUGEO_PROJ_HELMERT_DEGREES_V1;
  plan->coordinate_linear_unit = CUGEO_PROJ_HELMERT_METRES_V1;
  plan->translation_unit = CUGEO_PROJ_HELMERT_METRES_V1;
  plan->rotation_unit = CUGEO_PROJ_HELMERT_ARCSECONDS_V1;
  plan->scale_unit = CUGEO_PROJ_HELMERT_PPM_V1;
  plan->epoch_unit = CUGEO_PROJ_HELMERT_DECIMAL_YEARS_V1;
  plan->maximum_absolute_epoch_delta_years = 200.0;
  plan->longitude_min_degrees = -180.0;
  plan->longitude_max_degrees = 180.0;
  plan->latitude_min_degrees = -90.0;
  plan->latitude_max_degrees = 90.0;
  plan->height_min_metres = -200000.0;
  plan->height_max_metres = 200000.0;
  plan->epoch_min_year = 1900.0;
  plan->epoch_max_year = 2200.0;
}

void initialize_grs80(cugeo_proj_helmert_plan_v1* plan) {
  plan->source_semi_major_metres = 6378137.0;
  plan->source_eccentricity_squared = eccentricity_squared(298.257222101);
  plan->target_semi_major_metres = 6378137.0;
  plan->target_eccentricity_squared = eccentricity_squared(298.257222101);
  plan->reference_epoch_year = 2010.0;
}

}  // namespace

namespace cugeo_proj_helmert {

__host__ bool valid_plan(const cugeo_proj_helmert_plan_v1& p) {
  if (p.argument_layout_version != kArgumentLayoutVersion ||
      p.direction > CUGEO_PROJ_HELMERT_INVERSE_V1 || p.dimensions < 3 ||
      p.dimensions > 4 || !method_matches_convention(p) ||
      !method_matches_epoch_mode(p) || !all_parameter_values_finite(p)) {
    return false;
  }
  if (p.coordinate_angular_unit != CUGEO_PROJ_HELMERT_DEGREES_V1 ||
      p.coordinate_linear_unit != CUGEO_PROJ_HELMERT_METRES_V1 ||
      p.translation_unit != CUGEO_PROJ_HELMERT_METRES_V1 ||
      p.rotation_unit != CUGEO_PROJ_HELMERT_ARCSECONDS_V1 ||
      p.scale_unit != CUGEO_PROJ_HELMERT_PPM_V1 ||
      p.epoch_unit != CUGEO_PROJ_HELMERT_DECIMAL_YEARS_V1) {
    return false;
  }
  if (!(p.source_semi_major_metres > 0.0) ||
      !(p.target_semi_major_metres > 0.0) ||
      p.source_eccentricity_squared < 0.0 ||
      p.source_eccentricity_squared >= 1.0 ||
      p.target_eccentricity_squared < 0.0 ||
      p.target_eccentricity_squared >= 1.0 ||
      !(p.maximum_absolute_epoch_delta_years >= 0.0)) {
    return false;
  }
  if (!ordered_finite(p.longitude_min_degrees, p.longitude_max_degrees) ||
      !ordered_finite(p.latitude_min_degrees, p.latitude_max_degrees) ||
      !ordered_finite(p.height_min_metres, p.height_max_metres) ||
      !ordered_finite(p.epoch_min_year, p.epoch_max_year) ||
      p.longitude_min_degrees < -540.0 ||
      p.longitude_max_degrees > 540.0 ||
      p.latitude_min_degrees < -90.0 ||
      p.latitude_max_degrees > 90.0) {
    return false;
  }

  // Static methods must not hide active rate parameters. Dynamic methods use
  // a finite selected epoch and an explicit maximum extrapolation interval.
  const bool has_rates = p.dtx_metres_per_year != 0.0 ||
                         p.dty_metres_per_year != 0.0 ||
                         p.dtz_metres_per_year != 0.0 ||
                         p.drx_arcseconds_per_year != 0.0 ||
                         p.dry_arcseconds_per_year != 0.0 ||
                         p.drz_arcseconds_per_year != 0.0 ||
                         p.dscale_ppm_per_year != 0.0;
  if (p.epoch_mode == CUGEO_PROJ_HELMERT_STATIC_V1) {
    return !has_rates && host_effective_parameters_valid(p, 0.0);
  }
  if (p.maximum_absolute_epoch_delta_years <= 0.0) return false;
  if (p.epoch_mode == CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1) {
    const double dt = p.coordinate_epoch_year - p.reference_epoch_year;
    return p.coordinate_epoch_year >= p.epoch_min_year &&
           p.coordinate_epoch_year <= p.epoch_max_year &&
           std::abs(dt) <= p.maximum_absolute_epoch_delta_years &&
           host_effective_parameters_valid(p, dt);
  }
  const double minimum_dt =
      std::max(p.epoch_min_year - p.reference_epoch_year,
               -p.maximum_absolute_epoch_delta_years);
  const double maximum_dt =
      std::min(p.epoch_max_year - p.reference_epoch_year,
               p.maximum_absolute_epoch_delta_years);
  return minimum_dt <= maximum_dt &&
         host_effective_parameters_valid(p, minimum_dt) &&
         host_effective_parameters_valid(p, maximum_dt);
}

__host__ bool valid_context(const cugeo_proj_helmert_plan_v1& p,
                            const cugeo_proj_helmert_io_v1& io,
                            cudaStream_t stream) {
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current == nullptr) {
    return false;
  }
  if (stream != nullptr) {
    CUcontext stream_context = nullptr;
    if (cuStreamGetCtx(reinterpret_cast<CUstream>(stream), &stream_context) !=
            CUDA_SUCCESS ||
        stream_context != current) {
      return false;
    }
  }
  const void* pointers[] = {
      io.longitude.data,       io.latitude.data,
      io.height.data,          io.out_longitude.data,
      io.out_latitude.data,    io.out_height.data,
      io.status.data,          io.has_input_validity ? io.input_validity.data
                                                     : nullptr,
      io.has_output_validity ? io.output_validity.data : nullptr,
      p.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1 ? io.epoch.data
                                                       : nullptr,
      p.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1 ? io.out_epoch.data
                                                       : nullptr,
  };
  for (const void* pointer : pointers) {
    if (!pointer_in_context(pointer, current)) return false;
  }
  return true;
}

__host__ bool valid_io(const cugeo_proj_helmert_plan_v1& p,
                       const cugeo_proj_helmert_io_v1& io) {
  const size_t count = io.longitude.count;
  if (io.abi_size != sizeof(cugeo_proj_helmert_io_v1) || io.reserved != 0 ||
      !valid_buffer(io.longitude, count) || !valid_buffer(io.latitude, count) ||
      !valid_buffer(io.height, count) ||
      !valid_buffer(io.out_longitude, count) ||
      !valid_buffer(io.out_latitude, count) ||
      !valid_buffer(io.out_height, count) || !status_ok(io.status, count)) {
    return false;
  }
  if (p.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1) {
    if (p.dimensions != 4 || !valid_buffer(io.epoch, count) ||
        !valid_buffer(io.out_epoch, count)) {
      return false;
    }
  } else if (p.dimensions != 3) {
    return false;
  }
  if (io.has_input_validity > 1 || io.has_output_validity > 1) return false;
  if (io.has_input_validity && !bitmap_ok(&io.input_validity, count)) {
    return false;
  }
  return (!io.has_output_validity ||
          (bitmap_ok(&io.output_validity, count) &&
           cugeo_proj_bitmap_words_in_extent(&io.output_validity, count))) &&
         valid_overlap(p, io);
}

bool registered_plan_matches(const cugeo_proj_helmert_plan_v1& plan) {
  uint32_t profile = 0;
  if (plan.method_code == 9606 &&
      plan.source_semi_major_metres == 6378388.0) {
    profile = CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1;
  } else if (plan.method_code == 9607) {
    profile = CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1;
  } else if (plan.method_code == 1054) {
    profile = CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1;
  } else if (plan.method_code == 1057) {
    profile = CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1;
  } else {
    return false;
  }
  cugeo_proj_helmert_profile_options_v1 options{};
  options.abi_size = sizeof(options);
  options.profile = profile;
  options.direction = plan.direction;
  options.epoch_mode = plan.epoch_mode;
  options.coordinate_epoch_year = plan.coordinate_epoch_year;
  cugeo_proj_helmert_plan_v1 expected{};
  cugeo_proj_error ignored{sizeof(cugeo_proj_error), 0, {0}};
  return cugeo_proj_helmert_plan_from_profile_v1_impl(&options, &expected, &ignored) ==
             CUGEO_PROJ_SUCCESS &&
         std::memcmp(&expected, &plan, sizeof(plan)) == 0;
}

}  // namespace cugeo_proj_helmert

extern "C" cugeo_proj_error_code cugeo_proj_helmert_plan_from_profile_v1_impl(
    const cugeo_proj_helmert_profile_options_v1* options,
    cugeo_proj_helmert_plan_v1* out, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error)) {
    return CUGEO_PROJ_INVALID_ARGUMENT;
  }
  clear_public_error(error);
  if (options == nullptr || out == nullptr ||
      options->abi_size != sizeof(cugeo_proj_helmert_profile_options_v1)) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "invalid Helmert profile options or output descriptor");
  }
  for (uint32_t value : options->reserved) {
    if (value != 0) {
      return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                          "Helmert profile options reserved fields must be zero");
    }
  }
  if (options->direction > CUGEO_PROJ_HELMERT_INVERSE_V1) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "invalid Helmert operation direction");
  }

  cugeo_proj_helmert_plan_v1 plan;
  initialize_common_plan(&plan);
  plan.direction = options->direction;
  plan.epoch_mode = options->epoch_mode;
  plan.dimensions = options->epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1 ? 4 : 3;
  plan.coordinate_epoch_year = options->coordinate_epoch_year;

  switch (options->profile) {
    case CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1:
      if (options->epoch_mode != CUGEO_PROJ_HELMERT_STATIC_V1) {
        return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                            "EPSG:1840 is a static Helmert operation");
      }
      plan.method_code = 9606;
      plan.convention = CUGEO_PROJ_HELMERT_POSITION_VECTOR_V1;
      plan.source_semi_major_metres = 6378388.0;
      plan.source_eccentricity_squared = eccentricity_squared(297.0);
      plan.target_semi_major_metres = 6378137.0;
      plan.target_eccentricity_squared = eccentricity_squared(298.257223563);
      plan.tx_metres = -119.4248;
      plan.ty_metres = -303.65872;
      plan.tz_metres = -11.00061;
      plan.rx_arcseconds = 1.164298;
      plan.ry_arcseconds = 0.174458;
      plan.rz_arcseconds = 1.096259;
      plan.scale_difference_ppm = 3.657065;
      plan.reference_epoch_year = 0.0;
      plan.coordinate_epoch_year = 0.0;
      plan.longitude_min_degrees = 50.69;
      plan.longitude_max_degrees = 51.68;
      plan.latitude_min_degrees = 24.55;
      plan.latitude_max_degrees = 26.20;
      if (plan.direction == CUGEO_PROJ_HELMERT_INVERSE_V1) {
        // Conservative fp64 envelope of the registered source rectangle after
        // EPSG:1840, including both contracted height endpoints.
        plan.longitude_min_degrees = 50.689;
        plan.longitude_max_degrees = 51.68;
        plan.latitude_min_degrees = 24.5506;
        plan.latitude_max_degrees = 26.2008;
        plan.height_min_metres = -200031.0;
        plan.height_max_metres = 199974.0;
      }
      break;
    case CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1:
      if (options->epoch_mode != CUGEO_PROJ_HELMERT_STATIC_V1) {
        return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                            "static coordinate-frame profile requires static epoch mode");
      }
      initialize_grs80(&plan);
      plan.method_code = 9607;
      plan.convention = CUGEO_PROJ_HELMERT_COORDINATE_FRAME_V1;
      plan.tx_metres = 0.06155;
      plan.ty_metres = -0.01087;
      plan.tz_metres = -0.04019;
      plan.rx_arcseconds = -0.0394924;
      plan.ry_arcseconds = -0.0327221;
      plan.rz_arcseconds = -0.0328979;
      plan.scale_difference_ppm = -0.009994;
      plan.reference_epoch_year = 0.0;
      plan.coordinate_epoch_year = 0.0;
      plan.longitude_min_degrees = 93.41;
      plan.longitude_max_degrees = 173.34;
      plan.latitude_min_degrees = -60.55;
      plan.latitude_max_degrees = -8.47;
      if (plan.direction == CUGEO_PROJ_HELMERT_INVERSE_V1) {
        plan.longitude_max_degrees = 173.341;
        plan.latitude_max_degrees = -8.4699;
        plan.height_min_metres = -200001.0;
        plan.height_max_metres = 200001.0;
      }
      break;
    case CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1:
    case CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1:
      if (options->epoch_mode != CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1 &&
          options->epoch_mode != CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1) {
        return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                            "dynamic Helmert profile requires fixed or per-row epoch mode");
      }
      initialize_grs80(&plan);
      plan.method_code = options->profile == CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1
                             ? 1054
                             : 1057;
      plan.convention = options->profile == CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1
                            ? CUGEO_PROJ_HELMERT_POSITION_VECTOR_V1
                            : CUGEO_PROJ_HELMERT_COORDINATE_FRAME_V1;
      if (options->profile == CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1) {
        plan.tx_metres = -0.0016;
        plan.ty_metres = -0.0019;
        plan.tz_metres = -0.0024;
        plan.scale_difference_ppm = 0.00002;
        plan.dtz_metres_per_year = 0.0001;
        plan.dscale_ppm_per_year = -0.00003;
        if (plan.direction == CUGEO_PROJ_HELMERT_INVERSE_V1) {
          plan.height_min_metres = -200001.0;
          plan.height_max_metres = 200001.0;
        }
      } else {
        plan.tx_metres = 1.0053;
        plan.ty_metres = -1.90921;
        plan.tz_metres = -0.54157;
        plan.rx_arcseconds = 0.02678138;
        plan.ry_arcseconds = -0.00042027;
        plan.rz_arcseconds = 0.01093206;
        plan.scale_difference_ppm = 0.00036891;
        plan.dtx_metres_per_year = 0.00079;
        plan.dty_metres_per_year = -0.0006;
        plan.dtz_metres_per_year = -0.00144;
        plan.drx_arcseconds_per_year = 0.00006667;
        plan.dry_arcseconds_per_year = -0.00075744;
        plan.drz_arcseconds_per_year = -0.00005133;
        plan.dscale_ppm_per_year = -0.00007201;
        if (plan.direction == CUGEO_PROJ_HELMERT_FORWARD_V1) {
          // geographic_domain in helmert/rows.cuh retains the two actual
          // intervals.
          plan.longitude_min_degrees = -192.35;
          plan.longitude_max_degrees = 180.0;
          plan.latitude_min_degrees = 14.92;
          plan.latitude_max_degrees = 74.71;
        } else {
          plan.longitude_min_degrees = -180.0;
          plan.longitude_max_degrees = 180.0;
          plan.latitude_min_degrees = 14.9199;
          plan.latitude_max_degrees = 74.7101;
          plan.height_min_metres = -200003.0;
          plan.height_max_metres = 200003.0;
        }
      }
      break;
    default:
      return public_error(error, CUGEO_PROJ_UNSUPPORTED,
                          "Helmert profile is not registered");
  }
  if (!cugeo_proj_helmert::valid_plan(plan)) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "registered Helmert profile options are inconsistent");
  }
  *out = plan;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_plan_from_crs_v1_impl(
    const cugeo_proj_helmert_crs_options_v1* options,
    cugeo_proj_helmert_plan_v1* out, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (options == nullptr || options->abi_size != sizeof(*options) ||
      options->always_xy != 1 || options->allow_ballpark != 0 ||
      options->allow_network != 0 || options->reserved != 0) {
    return public_error(error, CUGEO_PROJ_UNSUPPORTED,
                        "Helmert CRS selection requires exact options, always_xy=1, ballpark=0, network=0");
  }
  uint32_t profile = 0;
  if (options->source_epsg == 4614 && options->target_epsg == 4979)
    profile = CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1;
  else if (options->source_epsg == 4283 && options->target_epsg == 7843)
    profile = CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1;
  else if (options->source_epsg == 7911 && options->target_epsg == 7912)
    profile = CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1;
  else if (options->source_epsg == 7912 && options->target_epsg == 6319)
    profile = CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1;
  else
    return public_error(error, CUGEO_PROJ_UNSUPPORTED,
                        "PROJ-selected CRS operation is not a registered Helmert profile");
  cugeo_proj_helmert_profile_options_v1 selected{};
  selected.abi_size = sizeof(selected);
  selected.profile = profile;
  selected.direction = options->direction;
  selected.epoch_mode = options->epoch_mode;
  selected.coordinate_epoch_year = options->coordinate_epoch_year;
  return cugeo_proj_helmert_plan_from_profile_v1_impl(&selected, out, error);
}
