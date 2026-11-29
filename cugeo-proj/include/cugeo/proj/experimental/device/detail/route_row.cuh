// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2016, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2016, 2017 Thomas Knudsen/SDFE
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2019, Even Rouault, <even.rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The step drivers and the Cartesian, geodetic, Helmert and grid operations are
// adapted from PROJ's fwd.cpp, inv.cpp, cart.cpp, helmert.cpp, grids.cpp and
// 4D_api.cpp; see THIRD_PARTY_NOTICES.md.

// Row functions for resolved routes. Each step reproduces the arithmetic of
// one PROJ step, including its unit preparation and finalization. Products
// and sums use explicit rounding where PROJ evaluates them without fused
// multiply-add.
#pragma once

#include <cugeo/proj/device_route_experimental.h>

#include <math_constants.h>

#include <cmath>
#include <cstdint>

namespace cugeo::proj::experimental::device_v1::detail::route {

inline constexpr double pi = 3.14159265358979323846;
inline constexpr double half_pi = 1.57079632679489661923;
inline constexpr double two_pi = 6.283185307179586476925;
inline constexpr double latitude_epsilon = 1e-12;

__device__ __forceinline__ double adjust_longitude(double longitude) {
  if (fabs(longitude) < pi + 1e-12) return longitude;
  double value = __dadd_rn(longitude, pi);
  value = __dsub_rn(value, __dmul_rn(two_pi, floor(value / two_pi)));
  return __dsub_rn(value, pi);
}

// PROJ's fwd_prepare/inv_prepare for the step's input units, with the
// HUGE_VAL checks of pj_fwd4d/pj_inv4d. Returns a cugeo_proj_row_failure.
__device__ __forceinline__ std::uint8_t prepare(
    const cugeo_proj_device_route_step_v1 &step, double &x, double &y,
    double &z) {
  const bool inverse = step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_INVERSE_V1;
  if (step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_SKIP_PREPARE_V1)
    return x == CUDART_INF ? CUGEO_PROJ_ROW_FAILURE_NUMERICAL
                           : CUGEO_PROJ_ROW_FAILURE_NONE;
  if (inverse) {
    if (x == CUDART_INF || y == CUDART_INF || z == CUDART_INF)
      return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
    if (step.right == CUGEO_PROJ_DEVICE_ROUTE_UNITS_RADIANS_V1)
      z = __dsub_rn(__dmul_rn(1.0, z), 0.0);
    return CUGEO_PROJ_ROW_FAILURE_NONE;
  }
  if (step.left != CUGEO_PROJ_DEVICE_ROUTE_UNITS_RADIANS_V1)
    return x == CUDART_INF || y == CUDART_INF || z == CUDART_INF
               ? CUGEO_PROJ_ROW_FAILURE_NUMERICAL
               : CUGEO_PROJ_ROW_FAILURE_NONE;
  if (step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_SOUTH_POLE_STRICT_V1) {
    if (fabs(y) > half_pi) {
      if (x == CUDART_INF || y == CUDART_INF)
        return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
      if ((y > 0.0 && y - half_pi > latitude_epsilon) ||
          (y < 0.0 && y - half_pi < -latitude_epsilon))
        return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
      if (y > half_pi) y = half_pi;
      if (y < -half_pi) y = -half_pi;
    }
    if (fabs(x) > pi) {
      if (fabs(x) > 10.0)
        return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
      x = adjust_longitude(x);
    }
    if (z == CUDART_INF) return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
  } else {
    if (x == CUDART_INF || y == CUDART_INF || z == CUDART_INF)
      return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
    if (fabs(y) - half_pi > latitude_epsilon || x > 10.0 || x < -10.0)
      return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
    if (y > half_pi) y = half_pi;
    if (y < -half_pi) y = -half_pi;
    x = adjust_longitude(x);
  }
  x = __dsub_rn(__dsub_rn(x, 0.0), 0.0);
  x = adjust_longitude(x);
  return CUGEO_PROJ_ROW_FAILURE_NONE;
}

// PROJ's fwd_finalize/inv_finalize for the step's output units.
__device__ __forceinline__ void finalize(
    const cugeo_proj_device_route_step_v1 &step, double &x, double &z) {
  if (step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_SKIP_FINALIZE_V1) return;
  if (step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_INVERSE_V1) {
    if (step.left == CUGEO_PROJ_DEVICE_ROUTE_UNITS_RADIANS_V1) {
      x = __dadd_rn(__dadd_rn(x, 0.0), 0.0);
      x = adjust_longitude(x);
    }
    return;
  }
  if (step.right == CUGEO_PROJ_DEVICE_ROUTE_UNITS_RADIANS_V1)
    z = __dmul_rn(1.0, __dadd_rn(z, 0.0));
}

// One PROJ step on one row: prepare, operate, the HUGE_VAL check on the
// result, and finalize. `operate` and the result are cugeo_proj_row_failure
// values. The coordinate is meaningful only when the result is NONE.
template <typename Operation>
__device__ __forceinline__ std::uint8_t step_row(
    const cugeo_proj_device_route_step_v1 &step, double &x, double &y, double &z,
    Operation operate) {
  std::uint8_t cause = prepare(step, x, y, z);
  if (cause == CUGEO_PROJ_ROW_FAILURE_NONE)
    cause = operate(step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_INVERSE_V1, x, y, z);
  if (cause == CUGEO_PROJ_ROW_FAILURE_NONE && x == CUDART_INF)
    cause = CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
  if (cause == CUGEO_PROJ_ROW_FAILURE_NONE) finalize(step, x, z);
  return cause;
}

__device__ __forceinline__ std::uint8_t step_failure_status(
    std::uint8_t cause) {
  return cause == CUGEO_PROJ_ROW_FAILURE_NUMERICAL ? CUGEO_PROJ_ROW_NUMERICAL_FAILURE
                                                : CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
}

__device__ __forceinline__ std::uint8_t axis_swap(
    const cugeo_proj_device_route_axis_swap_v1 &swap, double &x, double &y,
    double &z) {
  const double in_x = x, in_y = y, in_z = z;
  const auto swapped = [&](std::uint32_t axis, double kept) {
    if (axis >= swap.count) return kept;
    const std::uint32_t source = swap.source[axis];
    const double value = source == 0 ? in_x : (source == 1 ? in_y : in_z);
    return value * swap.sign[axis];
  };
  x = swapped(0, in_x);
  y = swapped(1, in_y);
  z = swapped(2, in_z);
  return CUGEO_PROJ_ROW_FAILURE_NONE;
}

__device__ __forceinline__ std::uint8_t unit_convert(
    const cugeo_proj_device_route_unit_convert_v1 &units, bool inverse, double &x,
    double &y, double &z) {
  if (inverse) {
    x = x / units.xy_factor;
    y = y / units.xy_factor;
    z = z / units.z_factor;
  } else {
    x = __dmul_rn(x, units.xy_factor);
    y = __dmul_rn(y, units.xy_factor);
    z = __dmul_rn(z, units.z_factor);
  }
  return CUGEO_PROJ_ROW_FAILURE_NONE;
}

__device__ __forceinline__ bool grid_contains(
    const cugeo_proj_device_route_grid_v1 &g, double longitude, double latitude) {
  if (!(latitude >= g.south && latitude <= g.north)) return false;
  if (g.flags & CUGEO_PROJ_DEVICE_ROUTE_GRID_FULL_WORLD_V1) return true;
  if (longitude < g.west)
    longitude = __dadd_rn(longitude, two_pi);
  else if (longitude > g.east)
    longitude = __dsub_rn(longitude, two_pi);
  return longitude >= g.west && longitude <= g.east;
}

__device__ __forceinline__ bool nodata(const cugeo_proj_device_route_grid_v1 &g,
                                       float value) {
  return ((g.flags & CUGEO_PROJ_DEVICE_ROUTE_GRID_HAS_NODATA_V1) &&
          value == g.nodata) ||
         isnan(value);
}

// PROJ's read_vgrid_value. Returns a cugeo_proj_row_failure, or NONE with
// `value` set. A NaN position yields HUGE_VAL without a failure, as in PROJ.
__device__ inline std::uint8_t grid_value(
    const cugeo_proj_device_route_grid_v1 *grids, std::uint32_t count,
    double longitude, double latitude, double multiplier, double &value) {
  if (isnan(latitude) || isnan(longitude)) {
    value = CUDART_INF;
    return CUGEO_PROJ_ROW_FAILURE_NONE;
  }
  const cugeo_proj_device_route_grid_v1 *found = nullptr;
  for (std::uint32_t k = 0; k < count; ++k) {
    if (grid_contains(grids[k], longitude, latitude)) {
      found = &grids[k];
      break;
    }
  }
  if (found == nullptr) return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID;
  const cugeo_proj_device_route_grid_v1 &g = *found;
  const bool full_world = g.flags & CUGEO_PROJ_DEVICE_ROUTE_GRID_FULL_WORLD_V1;
  const double width = static_cast<double>(g.width);
  double x = __dmul_rn(__dsub_rn(longitude, g.west), g.inverse_resolution_x);
  if (longitude < g.west) {
    x = full_world
            ? fmod(__dadd_rn(fmod(__dadd_rn(x, width), width), width), width)
            : __dmul_rn(__dsub_rn(__dadd_rn(longitude, two_pi), g.west),
                        g.inverse_resolution_x);
  } else if (longitude > g.east) {
    x = full_world
            ? fmod(__dadd_rn(fmod(__dadd_rn(x, width), width), width), width)
            : __dmul_rn(__dsub_rn(__dsub_rn(longitude, two_pi), g.west),
                        g.inverse_resolution_x);
  }
  double y = __dmul_rn(__dsub_rn(latitude, g.south), g.inverse_resolution_y);
  const long long ix = llround(floor(x));
  if (!(ix >= 0 && ix < static_cast<long long>(g.width)))
    return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID;
  const long long iy = llround(floor(y));
  x = __dsub_rn(x, static_cast<double>(ix));
  y = __dsub_rn(y, static_cast<double>(iy));
  long long ix2 = ix + 1;
  if (ix2 >= static_cast<long long>(g.width))
    ix2 = full_world ? 0 : static_cast<long long>(g.width) - 1;
  long long iy2 = iy + 1;
  if (iy2 >= static_cast<long long>(g.height))
    iy2 = static_cast<long long>(g.height) - 1;
  const long long top = static_cast<long long>(g.height) - 1;
  const long long w = static_cast<long long>(g.width);
  const float values[4] = {g.samples[(top - iy) * w + ix],
                           g.samples[(top - iy) * w + ix2],
                           g.samples[(top - iy2) * w + ix],
                           g.samples[(top - iy2) * w + ix2]};
  const double xy = __dmul_rn(x, y);
  const double weights[4] = {
      __dadd_rn(__dsub_rn(__dsub_rn(1.0, x), y), xy), __dsub_rn(x, xy),
      __dsub_rn(y, xy), xy};
  bool valid[4];
  int valid_count = 0;
  for (int k = 0; k < 4; ++k) {
    valid[k] = !nodata(g, values[k]);
    valid_count += valid[k];
  }
  double result;
  if (valid_count == 4) {
    result = __dmul_rn(static_cast<double>(values[0]), weights[0]);
    for (int k = 1; k < 4; ++k)
      result = __dadd_rn(result,
                         __dmul_rn(static_cast<double>(values[k]), weights[k]));
  } else if (valid_count == 0) {
    return CUGEO_PROJ_ROW_FAILURE_GRID_NODATA;
  } else {
    result = 0.0;
    double total = 0.0;
    if (valid[0]) {
      result = __dmul_rn(static_cast<double>(values[0]), weights[0]);
      total = weights[0];
    }
    for (int k = 1; k < 4; ++k) {
      if (!valid[k]) continue;
      result = __dadd_rn(result,
                         __dmul_rn(static_cast<double>(values[k]), weights[k]));
      total = __dadd_rn(total, weights[k]);
    }
    result = result / total;
  }
  value = __dmul_rn(result, multiplier);
  return CUGEO_PROJ_ROW_FAILURE_NONE;
}

__device__ __forceinline__ std::uint8_t vertical_grid_shift(
    const cugeo_proj_device_route_step_v1 &step,
    const cugeo_proj_device_route_grid_v1 *grids, bool inverse, double &x,
    double &y, double &z) {
  const cugeo_proj_device_route_vertical_grid_shift_v1 &shift =
      step.parameters.vertical_grid_shift;
  if (!(step.flags & CUGEO_PROJ_DEVICE_ROUTE_STEP_APPLIES_V1) ||
      shift.grid_count == 0)
    return CUGEO_PROJ_ROW_FAILURE_NONE;
  double value = 0.0;
  const std::uint8_t cause = grid_value(grids + shift.grid_first,
                                        shift.grid_count, x, y,
                                        shift.multiplier, value);
  if (cause == CUGEO_PROJ_ROW_FAILURE_NONE)
    z = inverse ? __dsub_rn(z, value) : __dadd_rn(z, value);
  return cause;
}

// PROJ's normal_radius_of_curvature.
__device__ __forceinline__ double normal_radius(double a, double es,
                                                double sin_latitude) {
  if (es == 0.0) return a;
  return a / sqrt(__dsub_rn(
                 1.0, __dmul_rn(__dmul_rn(es, sin_latitude), sin_latitude)));
}

// PROJ's cart forward.
__device__ __forceinline__ void cartesian(
    const cugeo_proj_device_route_cartesian_v1 &e, double &x, double &y,
    double &z) {
  const double cos_latitude = cos(y);
  const double sin_latitude = sin(y);
  const double n = normal_radius(e.semi_major, e.eccentricity_squared,
                                 sin_latitude);
  const double radius = __dmul_rn(__dadd_rn(n, z), cos_latitude);
  const double longitude = x;
  x = __dmul_rn(radius, cos(longitude));
  y = __dmul_rn(radius, sin(longitude));
  z = __dmul_rn(
      __dadd_rn(__dmul_rn(n, __dsub_rn(1.0, e.eccentricity_squared)), z),
      sin_latitude);
}

// PROJ's cart inverse, Bowring's method with its polar height rule.
__device__ __forceinline__ void geodetic(
    const cugeo_proj_device_route_cartesian_v1 &e, double &x, double &y,
    double &z) {
  const double es = e.eccentricity_squared;
  const double b_div_a = e.semi_minor_ratio;
  const double x_div_a = __dmul_rn(x, e.reciprocal_semi_major);
  const double y_div_a = __dmul_rn(y, e.reciprocal_semi_major);
  const double z_div_a = __dmul_rn(z, e.reciprocal_semi_major);
  const double p_div_a = sqrt(
      __dadd_rn(__dmul_rn(x_div_a, x_div_a), __dmul_rn(y_div_a, y_div_a)));
  const double p_b = __dmul_rn(p_div_a, b_div_a);
  const double norm =
      sqrt(__dadd_rn(__dmul_rn(z_div_a, z_div_a), __dmul_rn(p_b, p_b)));
  double c = 1.0, s = 0.0;
  if (norm != 0.0) {
    const double inverse_norm = 1.0 / norm;
    c = __dmul_rn(p_b, inverse_norm);
    s = __dmul_rn(z_div_a, inverse_norm);
  }
  const double y_phi = __dadd_rn(
      z_div_a,
      __dmul_rn(__dmul_rn(__dmul_rn(__dmul_rn(e.second_eccentricity_squared,
                                              b_div_a),
                                    s),
                          s),
                s));
  const double x_phi = __dsub_rn(
      p_div_a, __dmul_rn(__dmul_rn(__dmul_rn(es, c), c), c));
  const double norm_phi =
      sqrt(__dadd_rn(__dmul_rn(y_phi, y_phi), __dmul_rn(x_phi, x_phi)));
  double cos_latitude = 1.0, sin_latitude = 0.0;
  if (norm_phi != 0.0) {
    const double inverse_norm_phi = 1.0 / norm_phi;
    cos_latitude = __dmul_rn(x_phi, inverse_norm_phi);
    sin_latitude = __dmul_rn(y_phi, inverse_norm_phi);
  }
  double latitude;
  if (x_phi <= 0.0) {
    latitude = z >= 0.0 ? half_pi : -half_pi;
    cos_latitude = 0.0;
    sin_latitude = z >= 0.0 ? 1.0 : -1.0;
  } else {
    latitude = atan(y_phi / x_phi);
  }
  const double longitude = atan2(y_div_a, x_div_a);
  double height;
  if (cos_latitude < 1e-6) {
    const double cos_squared = __dmul_rn(cos_latitude, cos_latitude);
    const double sin_squared = __dmul_rn(sin_latitude, sin_latitude);
    const double b_squared = __dmul_rn(b_div_a, b_div_a);
    const double b_squared_sin_squared = __dmul_rn(b_squared, sin_squared);
    const double radius = __dmul_rn(
        e.semi_major,
        sqrt(__dadd_rn(cos_squared, __dmul_rn(b_squared, b_squared_sin_squared)) /
             __dadd_rn(cos_squared, b_squared_sin_squared)));
    height = __dsub_rn(fabs(z), radius);
  } else {
    const double n = normal_radius(e.semi_major, es, sin_latitude);
    height = __dsub_rn(__dmul_rn(e.semi_major, p_div_a) / cos_latitude, n);
  }
  x = longitude;
  y = latitude;
  z = height;
}

__device__ __forceinline__ std::uint8_t cartesian_step(
    const cugeo_proj_device_route_cartesian_v1 &e, bool inverse, double &x,
    double &y, double &z) {
  if (inverse)
    geodetic(e, x, y, z);
  else
    cartesian(e, x, y, z);
  return CUGEO_PROJ_ROW_FAILURE_NONE;
}

// PROJ's helmert_forward_3d/helmert_reverse_3d with a zero reference point.
__device__ __forceinline__ std::uint8_t helmert(
    const cugeo_proj_device_route_helmert_v1 &h, bool inverse, double &x,
    double &y, double &z) {
  const double *t = h.translation;
  const double *r = h.rotation;
  if (h.translation_only) {
    if (inverse) {
      x = __dsub_rn(x, t[0]);
      y = __dsub_rn(y, t[1]);
      z = __dsub_rn(z, t[2]);
    } else {
      x = __dadd_rn(x, t[0]);
      y = __dadd_rn(y, t[1]);
      z = __dadd_rn(z, t[2]);
    }
    return CUGEO_PROJ_ROW_FAILURE_NONE;
  }
  const auto row = [](double a, double b, double c, double u, double v,
                      double w) {
    return __dadd_rn(__dadd_rn(__dmul_rn(a, u), __dmul_rn(b, v)),
                     __dmul_rn(c, w));
  };
  if (inverse) {
    const double u = __dsub_rn(x, t[0]) / h.scale;
    const double v = __dsub_rn(y, t[1]) / h.scale;
    const double w = __dsub_rn(z, t[2]) / h.scale;
    x = __dadd_rn(row(r[0], r[3], r[6], u, v, w), 0.0);
    y = __dadd_rn(row(r[1], r[4], r[7], u, v, w), 0.0);
    z = __dadd_rn(row(r[2], r[5], r[8], u, v, w), 0.0);
  } else {
    const double u = x, v = y, w = z;
    x = __dadd_rn(__dmul_rn(h.scale, row(r[0], r[1], r[2], u, v, w)), t[0]);
    y = __dadd_rn(__dmul_rn(h.scale, row(r[3], r[4], r[5], u, v, w)), t[1]);
    z = __dadd_rn(__dmul_rn(h.scale, row(r[6], r[7], r[8], u, v, w)), t[2]);
  }
  return CUGEO_PROJ_ROW_FAILURE_NONE;
}

// PROJ's normalizeLongitude in pj_get_suggested_operation.
__device__ __forceinline__ double normalize_longitude(double x) {
  if (x > 180.0) {
    x = __dsub_rn(x, 360.0);
    if (x > 180.0) x = __dsub_rn(fmod(__dadd_rn(x, 180.0), 360.0), 180.0);
  } else if (x < -180.0) {
    x = __dadd_rn(x, 360.0);
    if (x < -180.0) x = __dsub_rn(fmod(__dadd_rn(x, 180.0), 360.0), 180.0);
  }
  return x;
}

__device__ __forceinline__ std::uint8_t region(
    const cugeo_proj_device_route_region_v1 &r, double x, double y) {
  if (r.longitude_axis == 1) x = normalize_longitude(x);
  if (r.longitude_axis == 2) y = normalize_longitude(y);
  const std::uint32_t count =
      r.count < CUGEO_PROJ_DEVICE_ROUTE_REGION_BOXES_V1
          ? r.count
          : CUGEO_PROJ_DEVICE_ROUTE_REGION_BOXES_V1;
  for (std::uint32_t k = 0; k < count; ++k) {
    const double *b = r.boxes[k];
    if (b[0] <= x && x <= b[2] && b[1] <= y && y <= b[3])
      return CUGEO_PROJ_ROW_FAILURE_NONE;
  }
  return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS;
}

__device__ __forceinline__ std::uint8_t apply_step(
    const cugeo_proj_device_route_step_v1 &step,
    const cugeo_proj_device_route_grid_v1 *grids, double &x, double &y,
    double &z) {
  switch (step.kind) {
    case CUGEO_PROJ_DEVICE_ROUTE_AXIS_SWAP_V1:
      return step_row(step, x, y, z, [&](bool, double &a, double &b,
                                         double &c) {
        return axis_swap(step.parameters.axis_swap, a, b, c);
      });
    case CUGEO_PROJ_DEVICE_ROUTE_UNIT_CONVERT_V1:
      return step_row(step, x, y, z, [&](bool inverse, double &a, double &b,
                                         double &c) {
        return unit_convert(step.parameters.unit_convert, inverse, a, b, c);
      });
    case CUGEO_PROJ_DEVICE_ROUTE_VERTICAL_GRID_SHIFT_V1:
      return step_row(step, x, y, z, [&](bool inverse, double &a, double &b,
                                         double &c) {
        return vertical_grid_shift(step, grids, inverse, a, b, c);
      });
    case CUGEO_PROJ_DEVICE_ROUTE_CARTESIAN_V1:
      return step_row(step, x, y, z, [&](bool inverse, double &a, double &b,
                                         double &c) {
        return cartesian_step(step.parameters.cartesian, inverse, a, b, c);
      });
    case CUGEO_PROJ_DEVICE_ROUTE_HELMERT_V1:
      return step_row(step, x, y, z, [&](bool inverse, double &a, double &b,
                                         double &c) {
        return helmert(step.parameters.helmert, inverse, a, b, c);
      });
    case CUGEO_PROJ_DEVICE_ROUTE_REGION_V1:
      return region(step.parameters.region, x, y);
    default:
      return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
  }
}

struct row_outcome final {
  std::uint8_t status;
  std::uint8_t failure;
};

// One valid row through every step, with the input and output checks of
// staged execution. The coordinate is meaningful only for CUGEO_PROJ_ROW_OK.
// Leased routes have no projection steps.
__device__ __forceinline__ row_outcome transform_row(
    const cugeo_proj_device_route_step_v1 *steps, std::uint32_t step_count,
    const cugeo_proj_device_route_grid_v1 *grids, double &x, double &y,
    double &z) {
  if (!isfinite(x) || !isfinite(y) || !isfinite(z))
    return {CUGEO_PROJ_ROW_INVALID_INPUT, CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT};
  double saved = 0.0;
  for (std::uint32_t k = 0; k < step_count; ++k) {
    if (steps[k].kind == CUGEO_PROJ_DEVICE_ROUTE_PUSH_V1) {
      saved = z;
      continue;
    }
    if (steps[k].kind == CUGEO_PROJ_DEVICE_ROUTE_POP_V1) {
      z = saved;
      continue;
    }
    const std::uint8_t cause = apply_step(steps[k], grids, x, y, z);
    if (cause != CUGEO_PROJ_ROW_FAILURE_NONE)
      return {step_failure_status(cause), cause};
  }
  if (!isfinite(x) || !isfinite(y) || !isfinite(z))
    return {CUGEO_PROJ_ROW_NUMERICAL_FAILURE, CUGEO_PROJ_ROW_FAILURE_NUMERICAL};
  return {CUGEO_PROJ_ROW_OK, CUGEO_PROJ_ROW_FAILURE_NONE};
}

}  // namespace cugeo::proj::experimental::device_v1::detail::route
