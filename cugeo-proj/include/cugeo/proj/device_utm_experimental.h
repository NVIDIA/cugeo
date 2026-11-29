// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_DEVICE_UTM_EXPERIMENTAL_H
#define CUGEO_PROJ_DEVICE_UTM_EXPERIMENTAL_H

#include "cugeo/proj/proj.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CUGEO_PROJ_DEVICE_UTM_API_VERSION 4u

typedef enum cugeo_proj_device_utm_direction {
  CUGEO_PROJ_DEVICE_UTM_FORWARD = 1,
  CUGEO_PROJ_DEVICE_UTM_INVERSE = 2,
} cugeo_proj_device_utm_direction;

/* Double-angle latitude series in PROJ 9.4--9.6, auxiliary-latitude
 * evaluation in PROJ 9.7 and later, strict southern pole preparation in 9.9.
 * Fused variants reproduce the loaded reference norm and series contraction. */
typedef enum cugeo_proj_utm_arithmetic {
  CUGEO_PROJ_UTM_DOUBLE_ANGLE = 1,
  CUGEO_PROJ_UTM_AUXILIARY_LATITUDE = 2,
  CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT = 3,
  CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED = 4,
  CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_FUSED = 5,
  CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED = 6,
  CUGEO_PROJ_UTM_DOUBLE_ANGLE_FUSED_LOOP = 7,
  CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_FUSED_LOOP = 8,
  CUGEO_PROJ_UTM_AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP = 9,
} cugeo_proj_utm_arithmetic;

/* Experimental source-level CUDA descriptor. This is not part of the stable
 * C ABI. It contains no runtime pointers. */
typedef struct cugeo_proj_device_utm_descriptor {
  uint32_t abi_size;
  uint32_t api_version;
  uint32_t direction;
  uint32_t zone;
  uint32_t south;
  uint32_t arithmetic_profile;
  uint32_t reserved[2];
  double semi_major_metres;
  double false_easting_metres;
  double false_northing_metres;
  double qn;
  double gaussian_to_geodetic[6];
  double geodetic_to_gaussian[6];
  double ellipsoidal_to_spherical[6];
  double spherical_to_ellipsoidal[6];
  uint8_t identity_sha256[32];
} cugeo_proj_device_utm_descriptor;

#ifdef __cplusplus
static_assert(sizeof(cugeo_proj_device_utm_descriptor) == 288);
static_assert(alignof(cugeo_proj_device_utm_descriptor) == alignof(double));
static_assert(offsetof(cugeo_proj_device_utm_descriptor, arithmetic_profile) == 20);
static_assert(offsetof(cugeo_proj_device_utm_descriptor, semi_major_metres) == 32);
static_assert(offsetof(cugeo_proj_device_utm_descriptor, identity_sha256) == 256);
#endif

/* Exports only a single-stage fixed-zone WGS84/UTM plan. Composed and general
 * Transverse Mercator plans are rejected. The caller initializes abi_size
 * and api_version; stale sizes or versions return UNSUPPORTED. */
cugeo_proj_error_code cugeo_proj_experimental_device_utm_export(
    const cugeo_proj_plan *plan, cugeo_proj_device_utm_descriptor *out,
    cugeo_proj_error *error);

#ifdef __cplusplus
}
#endif
#endif
