// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_PROJ_LOCAL_FRAME_H
#define CUGEO_PROJ_LOCAL_FRAME_H

#include <cugeo/proj/proj.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cugeo_proj_wgs84_enu_anchor {
  double longitude_degrees;
  double latitude_degrees;
  double ellipsoidal_height_metres;
} cugeo_proj_wgs84_enu_anchor;

/* Detached, copyable FP64 representation of EPSG:4978 positions in metres.
 * Rows of local_axis_ecef_rows are East, North, Up expressed in ECEF.
 * With column vectors: local = B * (ecef - origin),
 * ecef = origin + transpose(B) * local. In a row-vector local-to-ECEF 4x4
 * matrix, B occupies rows 0..2 and origin is row 3's translation.
 * No CRS operation, datum realization or epoch is selected by this value.
 * Initialize abi_size before preparation; copy successful values unchanged. */
typedef struct cugeo_proj_wgs84_enu_frame {
  uint32_t abi_size;
  uint32_t reserved;
  cugeo_proj_wgs84_enu_anchor anchor;
  double ecef_origin_metres[3];
  double local_axis_ecef_rows[9];
} cugeo_proj_wgs84_enu_frame;

/* With valid descriptors, synchronous host arithmetic performs no allocation,
 * CUDA/PROJ initialization or file/network access. No handles or borrowed
 * lifetime persist after return.
 * Requires finite longitude [-180,180], latitude [-90,90] and height metres;
 * violations return ROW_INVALID_INPUT in *status. Cardinal angles have exact
 * sine/cosine values; longitude defines East/North even at either pole.
 * An unrepresentable origin returns ROW_NUMERICAL_FAILURE. On a row failure
 * all frame doubles are quiet NaN, reserved=0, abi_size remains initialized.
 * On success *status=ROW_OK and the anchor is copied exactly.
 *
 * For all three functions, SUCCESS is the call result even for a row failure.
 * Required pointers must be nonnull, aligned, readable/writable as declared,
 * and their ranges disjoint, including error when supplied. Null, misaligned
 * or overlapping arguments return INVALID_ARGUMENT without writing anything.
 * An incorrect abi_size returns INVALID_ARGUMENT; frame/coordinate output
 * and status remain unchanged. An invalid error descriptor changes nothing.
 * A valid optional error is cleared on a successful call. No NULL row exists. */
cugeo_proj_error_code cugeo_proj_wgs84_enu_frame_prepare(
    const cugeo_proj_wgs84_enu_anchor *anchor,
    cugeo_proj_wgs84_enu_frame *out, uint8_t *status, cugeo_proj_error *error);

/* Map one position in metres with an unchanged successfully prepared frame.
 * Nonfinite coordinates return ROW_INVALID_INPUT. Nonfinite intermediate or
 * output arithmetic returns ROW_NUMERICAL_FAILURE. Failed outputs are three
 * quiet NaNs; successful outputs set ROW_OK. Exact in-place mapping is not
 * admitted. reserved must be zero or INVALID_ARGUMENT leaves output/status
 * unchanged. No CUDA activity or implicit coordinate transfer. */
cugeo_proj_error_code cugeo_proj_wgs84_enu_to_local(
    const cugeo_proj_wgs84_enu_frame *frame, const double ecef[3],
    double out[3], uint8_t *status, cugeo_proj_error *error);
cugeo_proj_error_code cugeo_proj_wgs84_enu_to_ecef(
    const cugeo_proj_wgs84_enu_frame *frame, const double enu[3],
    double out[3], uint8_t *status, cugeo_proj_error *error);

#ifdef __cplusplus
}
#endif
#endif
