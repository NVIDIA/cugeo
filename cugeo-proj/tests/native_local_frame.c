// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/local_frame.h>
#include <proj.h>
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static double maximum_error;
static size_t comparisons;

static void near(double actual, double expected, double tolerance) {
  assert(isfinite(actual) && isfinite(expected));
  const double error = fabs(actual - expected);
  if (error > maximum_error) maximum_error = error;
  if (error > tolerance) {
    fprintf(stderr, "actual %.17g expected %.17g error %.17g tolerance %.17g\n",
            actual, expected, error, tolerance);
    assert(error <= tolerance);
  }
  ++comparisons;
}

static cugeo_proj_wgs84_enu_frame prepare(double lon, double lat, double h) {
  cugeo_proj_wgs84_enu_frame result = {0}; result.abi_size = sizeof(result);
  const cugeo_proj_wgs84_enu_anchor anchor = {lon, lat, h};
  uint8_t status = 255;
  cugeo_proj_error error = {sizeof(error), 99, "stale"};
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor, &result, &status, &error) == CUGEO_PROJ_SUCCESS);
  assert(status == CUGEO_PROJ_ROW_OK && error.code == 0 && error.message[0] == 0);
  assert(!memcmp(&anchor, &result.anchor, sizeof(anchor)));
  assert(result.reserved == 0);
  return result;
}

static void oracle(void) {
  PJ_CONTEXT *ctx = proj_context_create(); assert(ctx);
  proj_context_set_enable_network(ctx, 0);
  PJ *cart = proj_create(ctx, "+proj=cart +ellps=WGS84"); assert(cart);
  assert(proj_angular_input(cart, PJ_FWD) && !proj_degree_input(cart, PJ_FWD));
  assert(!proj_angular_output(cart, PJ_FWD));
  const double anchors[][3] = {
    {0, 0, 0}, {90, 90, 0}, {-90, -90, -100}, {180, 0, 50}, {-180, 35, -50},
    {2.2945, 48.8584, 33}, {-122.4194, 37.7749, 140}, {145, -42, -500},
    {179.999999, -89.999999, 200000}, {-179.999999, 89.999999, -200000},
  };
  const double offsets[][3] = {{0,0,0}, {1,0,0}, {0,1,0}, {0,0,1}, {17,-31,73}, {-700,200,-50}};
  const double pi = acos(-1.0);
  for (size_t a = 0; a < sizeof(anchors)/sizeof(*anchors); ++a) {
    const double *anchor = anchors[a];
    const cugeo_proj_wgs84_enu_frame frame = prepare(anchor[0], anchor[1], anchor[2]);
    const PJ_COORD origin = proj_trans(cart, PJ_FWD,
        proj_coord(anchor[0]*pi/180, anchor[1]*pi/180, anchor[2], 0));
    assert(proj_errno(cart) == 0);
    for (int i = 0; i < 3; ++i) near(frame.ecef_origin_metres[i], origin.v[i], 1e-6);
    char definition[512];
    snprintf(definition, sizeof(definition),
        "+proj=topocentric +ellps=WGS84 +lon_0=%.17g +lat_0=%.17g +h_0=%.17g",
        anchor[0], anchor[1], anchor[2]);
    PJ *topo = proj_create(ctx, definition); assert(topo);
    assert(!proj_angular_input(topo, PJ_FWD) && !proj_angular_output(topo, PJ_FWD));
    assert(!proj_angular_input(topo, PJ_INV) && !proj_angular_output(topo, PJ_INV));
    char pipeline[1024];
    snprintf(pipeline, sizeof(pipeline),
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        "+step +proj=cart +ellps=WGS84 +step %s", definition);
    PJ *geographic = proj_create(ctx, pipeline); assert(geographic);
    assert(proj_degree_input(geographic, PJ_FWD));
    for (size_t d = 0; d < sizeof(offsets)/sizeof(*offsets); ++d) {
      const double *offset = offsets[d];
      const double ecef[3] = {origin.v[0]+offset[0], origin.v[1]+offset[1], origin.v[2]+offset[2]};
      double local[3], reconstructed[3]; uint8_t status = 255;
      const PJ_COORD wanted = proj_trans(topo, PJ_FWD, proj_coord(ecef[0],ecef[1],ecef[2],0));
      assert(proj_errno(topo) == 0);
      assert(cugeo_proj_wgs84_enu_to_local(&frame, ecef, local, &status, NULL) == CUGEO_PROJ_SUCCESS);
      assert(status == CUGEO_PROJ_ROW_OK);
      for (int i = 0; i < 3; ++i) near(local[i], wanted.v[i], 1e-6);
      const PJ_COORD expected = proj_trans(topo, PJ_INV, proj_coord(offset[0],offset[1],offset[2],0));
      assert(proj_errno(topo) == 0);
      assert(cugeo_proj_wgs84_enu_to_ecef(&frame, offset, reconstructed, &status, NULL) == CUGEO_PROJ_SUCCESS);
      assert(status == CUGEO_PROJ_ROW_OK);
      for (int i = 0; i < 3; ++i) near(reconstructed[i], expected.v[i], 1e-6);
    }
    const double lon = anchor[0] * 0.999, lat = anchor[1] * 0.999, h = anchor[2] + 13;
    const PJ_COORD xyz = proj_trans(cart, PJ_FWD, proj_coord(lon*pi/180,lat*pi/180,h,0));
    const PJ_COORD expected = proj_trans(geographic, PJ_FWD, proj_coord(lon,lat,h,0));
    assert(proj_errno(cart) == 0 && proj_errno(geographic) == 0);
    double local[3]; uint8_t status = 255;
    assert(cugeo_proj_wgs84_enu_to_local(&frame, xyz.v, local, &status, NULL) == CUGEO_PROJ_SUCCESS);
    assert(status == CUGEO_PROJ_ROW_OK);
    for (int i = 0; i < 3; ++i) near(local[i], expected.v[i], 1e-6);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
      double dot = 0;
      for (int k = 0; k < 3; ++k) dot += frame.local_axis_ecef_rows[i*3+k]*frame.local_axis_ecef_rows[j*3+k];
      near(dot, i==j ? 1 : 0, 5e-16);
    }
    proj_destroy(geographic); proj_destroy(topo);
  }
  proj_destroy(cart); proj_context_destroy(ctx);
}

static void covariance(void) {
  const cugeo_proj_wgs84_enu_frame frame = prepare(90, 0, 0);
  const double expected_basis[9] = {-1,0,0, 0,0,1, 0,1,0};
  for (int i = 0; i < 9; ++i) near(frame.local_axis_ecef_rows[i], expected_basis[i], 0);
  /* SPD covariance with distinct variances and off-diagonals: exact axis model. */
  const double covariance[9] = {4,2,3, 2,9,5, 3,5,16};
  const double expected[9] = {4,-3,-2, -3,16,5, -2,5,9};
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    double value = 0;
    for (int k = 0; k < 3; ++k) for (int l = 0; l < 3; ++l)
      value += frame.local_axis_ecef_rows[i*3+k] * covariance[k*3+l] * frame.local_axis_ecef_rows[j*3+l];
    near(value, expected[i*3+j], 0);
  }
}

static void errors(void) {
  const double invalid[][3] = {
    {NAN,0,0}, {INFINITY,0,0}, {-INFINITY,0,0}, {0,NAN,0}, {0,INFINITY,0}, {0,-INFINITY,0},
    {0,0,NAN}, {0,0,INFINITY}, {0,0,-INFINITY},
    {180.0001,0,0}, {-180.0001,0,0}, {0,90.0001,0}, {0,-90.0001,0},
    {0x1.6800000000001p+7,0,0}, {0,0x1.6800000000001p+6,0},
  };
  for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
    cugeo_proj_wgs84_enu_frame frame; memset(&frame, 0xA5, sizeof(frame)); frame.abi_size = sizeof(frame);
    cugeo_proj_wgs84_enu_anchor anchor = {invalid[i][0], invalid[i][1], invalid[i][2]};
    uint8_t status = 255;
    assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor, &frame, &status, NULL) == CUGEO_PROJ_SUCCESS);
    assert(status == CUGEO_PROJ_ROW_INVALID_INPUT && frame.reserved == 0);
    assert(isnan(frame.anchor.longitude_degrees) && isnan(frame.anchor.latitude_degrees) && isnan(frame.anchor.ellipsoidal_height_metres));
    for (int j = 0; j < 3; ++j) assert(isnan(frame.ecef_origin_metres[j]));
    for (int j = 0; j < 9; ++j) assert(isnan(frame.local_axis_ecef_rows[j]));
  }
  const cugeo_proj_wgs84_enu_frame huge = prepare(0,0,DBL_MAX);
  double output[3], input[3] = {-DBL_MAX,0,0}; uint8_t status = 255;
  assert(cugeo_proj_wgs84_enu_to_local(&huge,input,output,&status,NULL) == CUGEO_PROJ_SUCCESS);
  assert(status == CUGEO_PROJ_ROW_NUMERICAL_FAILURE);
  for (int i = 0; i < 3; ++i) assert(isnan(output[i]));
  input[0]=0; input[2]=DBL_MAX;
  assert(cugeo_proj_wgs84_enu_to_ecef(&huge,input,output,&status,NULL) == CUGEO_PROJ_SUCCESS);
  assert(status == CUGEO_PROJ_ROW_NUMERICAL_FAILURE);
  for (int i = 0; i < 3; ++i) assert(isnan(output[i]));
  for (int axis = 0; axis < 3; ++axis) for (int kind = 0; kind < 3; ++kind) {
    double values[3] = {0,0,0}; values[axis] = kind==0 ? NAN : kind==1 ? INFINITY : -INFINITY;
    assert(cugeo_proj_wgs84_enu_to_local(&huge,values,output,&status,NULL) == CUGEO_PROJ_SUCCESS);
    assert(status == CUGEO_PROJ_ROW_INVALID_INPUT);
    for (int i = 0; i < 3; ++i) assert(isnan(output[i]));
    assert(cugeo_proj_wgs84_enu_to_ecef(&huge,values,output,&status,NULL) == CUGEO_PROJ_SUCCESS);
    assert(status == CUGEO_PROJ_ROW_INVALID_INPUT);
    for (int i = 0; i < 3; ++i) assert(isnan(output[i]));
  }
  cugeo_proj_wgs84_enu_frame frame = prepare(-0.0, -0.0, 0);
  assert(signbit(frame.anchor.longitude_degrees) && signbit(frame.anchor.latitude_degrees));
  const cugeo_proj_wgs84_enu_frame saved = frame;
  cugeo_proj_error error = {sizeof(error), 99, "sentinel"};
  cugeo_proj_wgs84_enu_anchor anchor = {0,0,0};
  status = 77; frame.abi_size = 4;
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor,&frame,&status,&error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(status == 77 && frame.abi_size == 4 && error.code == CUGEO_PROJ_INVALID_ARGUMENT);
  frame = saved; error.abi_size = 4;
  const cugeo_proj_error saved_error = error;
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor,&frame,&status,&error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(status == 77 && !memcmp(&saved,&frame,sizeof(frame)) && !memcmp(&error,&saved_error,sizeof(error)));
  assert(cugeo_proj_wgs84_enu_frame_prepare(&frame.anchor,&frame,&status,NULL) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(!memcmp(&frame,&saved,sizeof(frame)) && status == 77);
  assert(cugeo_proj_wgs84_enu_frame_prepare(NULL,&frame,&status,NULL) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor,NULL,&status,NULL) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor,&frame,NULL,NULL) == CUGEO_PROJ_INVALID_ARGUMENT);
  double coordinates[3] = {1,2,3};
  assert(cugeo_proj_wgs84_enu_to_local(&frame,coordinates,coordinates,&status,NULL) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(coordinates[0] == 1 && coordinates[1] == 2 && coordinates[2] == 3 && status == 77);
  frame.reserved = 1;
  assert(cugeo_proj_wgs84_enu_to_ecef(&frame,coordinates,output,&status,NULL) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(status == 77);
}

static void abi_controls(void) {
  cugeo_proj_wgs84_enu_frame frame = prepare(2.2945, 48.8584, 33);
  const cugeo_proj_wgs84_enu_frame saved_frame = frame;
  cugeo_proj_wgs84_enu_anchor anchor = {13, -22, 99};
  const cugeo_proj_wgs84_enu_anchor saved_anchor = anchor;
  cugeo_proj_error error = {sizeof(error), 99, "sentinel"};
  const cugeo_proj_error saved_error = error;
  double input[3] = {17, -31, 73}, output[3] = {4, 5, 6};
  const double saved_input[3] = {17, -31, 73}, saved_output[3] = {4, 5, 6};
  uint8_t status = 77;

  _Alignas(cugeo_proj_error) unsigned char error_bytes[sizeof(error) + 1];
  _Alignas(cugeo_proj_wgs84_enu_anchor) unsigned char anchor_bytes[sizeof(anchor) + 1];
  _Alignas(cugeo_proj_wgs84_enu_frame) unsigned char frame_bytes[sizeof(frame) + 1];
  _Alignas(double) unsigned char position_bytes[sizeof(input) + 1];
  memset(error_bytes, 0xA5, sizeof(error_bytes));
  memset(anchor_bytes, 0xA5, sizeof(anchor_bytes));
  memset(frame_bytes, 0xA5, sizeof(frame_bytes));
  memset(position_bytes, 0xA5, sizeof(position_bytes));
  memcpy(error_bytes + 1, &error, sizeof(error));
  memcpy(anchor_bytes + 1, &anchor, sizeof(anchor));
  memcpy(frame_bytes + 1, &frame, sizeof(frame));
  memcpy(position_bytes + 1, input, sizeof(input));
  unsigned char saved_error_bytes[sizeof(error_bytes)], saved_anchor_bytes[sizeof(anchor_bytes)];
  unsigned char saved_frame_bytes[sizeof(frame_bytes)], saved_position_bytes[sizeof(position_bytes)];
  memcpy(saved_error_bytes, error_bytes, sizeof(error_bytes));
  memcpy(saved_anchor_bytes, anchor_bytes, sizeof(anchor_bytes));
  memcpy(saved_frame_bytes, frame_bytes, sizeof(frame_bytes));
  memcpy(saved_position_bytes, position_bytes, sizeof(position_bytes));

  /* Copy raw pointer representations; C never dereferences misaligned values. */
  unsigned char *address = error_bytes + 1;
  cugeo_proj_error *misaligned_error;
  _Static_assert(sizeof(misaligned_error) == sizeof(address), "object pointer representation");
  memcpy(&misaligned_error, &address, sizeof(misaligned_error));
  address = anchor_bytes + 1;
  cugeo_proj_wgs84_enu_anchor *misaligned_anchor;
  _Static_assert(sizeof(misaligned_anchor) == sizeof(address), "object pointer representation");
  memcpy(&misaligned_anchor, &address, sizeof(misaligned_anchor));
  address = frame_bytes + 1;
  cugeo_proj_wgs84_enu_frame *misaligned_frame;
  _Static_assert(sizeof(misaligned_frame) == sizeof(address), "object pointer representation");
  memcpy(&misaligned_frame, &address, sizeof(misaligned_frame));
  address = position_bytes + 1;
  double *misaligned_position;
  _Static_assert(sizeof(misaligned_position) == sizeof(address), "object pointer representation");
  memcpy(&misaligned_position, &address, sizeof(misaligned_position));

  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor, &frame, &status, misaligned_error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(status == 77 && !memcmp(&frame, &saved_frame, sizeof(frame)) && !memcmp(&anchor, &saved_anchor, sizeof(anchor)));
  assert(!memcmp(error_bytes, saved_error_bytes, sizeof(error_bytes)));
  assert(cugeo_proj_wgs84_enu_frame_prepare(misaligned_anchor, &frame, &status, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(status == 77 && !memcmp(&frame, &saved_frame, sizeof(frame)) && !memcmp(&error, &saved_error, sizeof(error)));
  assert(!memcmp(anchor_bytes, saved_anchor_bytes, sizeof(anchor_bytes)));
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor, misaligned_frame, &status, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(status == 77 && !memcmp(frame_bytes, saved_frame_bytes, sizeof(frame_bytes)) && !memcmp(&error, &saved_error, sizeof(error)));
  assert(!memcmp(&anchor, &saved_anchor, sizeof(anchor)));

  union {
    cugeo_proj_error error;
    cugeo_proj_wgs84_enu_frame frame;
    double position[3];
  } overlap;
  memset(&overlap, 0xA5, sizeof(overlap));
  overlap.error = saved_error;
  unsigned char saved_overlap[sizeof(overlap)];
  memcpy(saved_overlap, &overlap, sizeof(overlap));
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor, &overlap.frame, &status, &overlap.error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(status == 77 && !memcmp(&overlap, saved_overlap, sizeof(overlap)) && !memcmp(&anchor, &saved_anchor, sizeof(anchor)));
  assert(cugeo_proj_wgs84_enu_frame_prepare(&anchor, &frame, (uint8_t *)&error.code, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(!memcmp(&error, &saved_error, sizeof(error)) && !memcmp(&frame, &saved_frame, sizeof(frame)) && status == 77);
  assert(!memcmp(&anchor, &saved_anchor, sizeof(anchor)));

  typedef cugeo_proj_error_code (*map_position)(const cugeo_proj_wgs84_enu_frame *, const double *, double *, uint8_t *, cugeo_proj_error *);
  const map_position mappings[] = {cugeo_proj_wgs84_enu_to_local, cugeo_proj_wgs84_enu_to_ecef};
  for (size_t i = 0; i < sizeof(mappings)/sizeof(*mappings); ++i) {
    assert(mappings[i](&frame, input, output, &status, misaligned_error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(status == 77 && !memcmp(error_bytes, saved_error_bytes, sizeof(error_bytes)) && !memcmp(output, saved_output, sizeof(output)));
    assert(!memcmp(&frame, &saved_frame, sizeof(frame)) && !memcmp(input, saved_input, sizeof(input)));
    assert(mappings[i](misaligned_frame, input, output, &status, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(status == 77 && !memcmp(frame_bytes, saved_frame_bytes, sizeof(frame_bytes)) && !memcmp(output, saved_output, sizeof(output)));
    assert(!memcmp(&error, &saved_error, sizeof(error)) && !memcmp(input, saved_input, sizeof(input)));
    assert(mappings[i](&frame, misaligned_position, output, &status, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(status == 77 && !memcmp(position_bytes, saved_position_bytes, sizeof(position_bytes)) && !memcmp(output, saved_output, sizeof(output)));
    assert(!memcmp(&frame, &saved_frame, sizeof(frame)) && !memcmp(&error, &saved_error, sizeof(error)));
    assert(mappings[i](&frame, input, misaligned_position, &status, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(status == 77 && !memcmp(position_bytes, saved_position_bytes, sizeof(position_bytes)) && !memcmp(input, saved_input, sizeof(input)));
    assert(!memcmp(&frame, &saved_frame, sizeof(frame)) && !memcmp(&error, &saved_error, sizeof(error)));
    assert(mappings[i](&frame, input, overlap.position, &status, &overlap.error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(status == 77 && !memcmp(&overlap, saved_overlap, sizeof(overlap)) && !memcmp(&frame, &saved_frame, sizeof(frame)));
    assert(!memcmp(input, saved_input, sizeof(input)));
    assert(mappings[i](&frame, input, output, (uint8_t *)&error.code, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(!memcmp(&error, &saved_error, sizeof(error)) && !memcmp(output, saved_output, sizeof(output)) && status == 77);
    assert(!memcmp(&frame, &saved_frame, sizeof(frame)) && !memcmp(input, saved_input, sizeof(input)));
    assert(mappings[i](&frame, input, frame.ecef_origin_metres, &status, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(status == 77 && !memcmp(&frame, &saved_frame, sizeof(frame)) && !memcmp(&error, &saved_error, sizeof(error)));
    assert(!memcmp(input, saved_input, sizeof(input)));

    frame.reserved = 1;
    const cugeo_proj_wgs84_enu_frame reserved_frame = frame;
    assert(mappings[i](&frame, input, output, &status, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
    assert(status == 77 && !memcmp(output, saved_output, sizeof(output)) && !memcmp(&frame, &reserved_frame, sizeof(frame)));
    assert(!memcmp(input, saved_input, sizeof(input)) && error.abi_size == sizeof(error) && error.code == CUGEO_PROJ_INVALID_ARGUMENT);
    frame.reserved = 0;
    error = saved_error;
  }
  puts("local-frame ABI alignment, overlap and no-write controls passed");
}

int main(void) {
  printf("Linked oracle: %s; cart and topocentric explicitly +ellps=WGS84; EPSG:9836/9837\n", proj_info().release);
  oracle(); covariance(); errors(); abi_controls();
  assert(comparisons > 0);
  printf("local-frame: %zu independent component/invariant comparisons, max error %.17g; typed errors passed\n", comparisons, maximum_error);
  return 0;
}
