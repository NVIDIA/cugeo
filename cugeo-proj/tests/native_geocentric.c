// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/geocentric.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *message) {
  fprintf(stderr, "native geocentric failure: %s\n", message);
  exit(1);
}

static void check(cugeo_proj_error_code code, const cugeo_proj_error *error,
                  const char *operation) {
  if (code != CUGEO_PROJ_SUCCESS) {
    fprintf(stderr, "native geocentric %s: %s\n", operation,
            error->message);
    exit(1);
  }
}

static cugeo_proj_buffer buffer(void *data, size_t extent, size_t offset,
                             size_t stride, size_t count) {
  cugeo_proj_buffer result = {sizeof(result), 0, data, extent, offset, stride,
                           count};
  return result;
}

static cugeo_proj_buffer contiguous(double *data, size_t count) {
  return buffer(data, count * sizeof(double), 0, sizeof(double), count);
}

static cugeo_proj_buffer unused_buffer(void) {
  cugeo_proj_buffer result = {sizeof(result), 0, NULL, 0, 0, 0, 0};
  return result;
}

static cugeo_proj_status_buffer statuses(uint8_t *data, size_t count) {
  cugeo_proj_status_buffer result = {sizeof(result), 0, data, count, 0, 1,
                                  count};
  return result;
}

static cugeo_proj_geocentric_plan_v1 make_profile(uint32_t profile,
                                               uint32_t direction,
                                               uint32_t dimensions) {
  cugeo_proj_geocentric_plan_options_v1 options = {
      sizeof(options), profile, direction, dimensions, 1, 0, 0, 0};
  cugeo_proj_geocentric_plan_v1 plan = {0};
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_plan_create_v1(&options, &plan, &error), &error,
        "plan creation");
  return plan;
}

static cugeo_proj_geocentric_plan_v1 make_plan(uint32_t direction) {
  return make_profile(CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1,
                      direction, 3);
}

static int near(double actual, double expected, double tolerance) {
  return isfinite(actual) && fabs(actual - expected) <= tolerance;
}

/* Longitude is undefined at a pole; the host path returns the runtime PROJ's
   choice, which differs between PROJ builds, so only its range is the contract. */
static int pole_longitude(double longitude) {
  return isfinite(longitude) && fabs(longitude) <= 180.0;
}

static int quiet_nan(double value) {
  uint64_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  return (bits & UINT64_C(0x7ff0000000000000)) ==
             UINT64_C(0x7ff0000000000000) &&
         (bits & UINT64_C(0x0008000000000000)) != 0;
}

static void forward_contract(void) {
  const double a = 6378137.0;
  const double e2 = 0.0066943799901413165;
  const double b = a * sqrt(1.0 - e2);
  double longitude[] = {0.0, 90.0, 180.0, -180.0, 0.0,
                        0.0, 0.0,  NAN,   0.0};
  double latitude[] = {0.0, 0.0, 0.0, 0.0, 90.0, -90.0, 0.0, 0.0, 91.0};
  double height[] = {0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 200000.0, 0.0, 0.0};
  double x[9] = {0}, y[9] = {0}, z[9] = {0};
  uint8_t status[9] = {255, 255, 255, 255, 255, 255, 255, 255, 255};
  uint8_t input_bits[] = {0xf8, 0x0b};
  uint8_t output_bits[] = {0x05, 0xf0};
  cugeo_proj_bitmap input_validity = {sizeof(input_validity), 0, input_bits,
                                    sizeof(input_bits), 3, 9};
  cugeo_proj_bitmap output_validity = {sizeof(output_validity), 0, output_bits,
                                     sizeof(output_bits), 3, 9};
  cugeo_proj_geocentric_io_v1 io = {
      sizeof(io),       0,
      contiguous(longitude, 9), contiguous(latitude, 9),
      contiguous(height, 9),    contiguous(x, 9),
      contiguous(y, 9),         contiguous(z, 9),
      &input_validity,           &output_validity,
      statuses(status, 9)};
  cugeo_proj_geocentric_plan_v1 plan =
      make_plan(CUGEO_PROJ_GEOCENTRIC_FORWARD_V1);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error), &error,
        "forward transform");

  for (size_t row = 0; row < 7; ++row) {
    if (status[row] != CUGEO_PROJ_ROW_OK) fail("forward analytic row rejected");
  }
  if (status[7] != CUGEO_PROJ_ROW_NULL_INPUT ||
      status[8] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN)
    fail("forward status precedence differs from contract");
  if (output_bits[0] != 0xfd || output_bits[1] != 0xfb)
    fail("sliced output validity or surrounding bits changed");
  if (!near(x[0], a, 1e-9) || !near(y[0], 0.0, 1e-9) ||
      !near(z[0], 0.0, 1e-9) || !near(x[1], 0.0, 1e-9) ||
      !near(y[1], a, 1e-9) || !near(z[1], 0.0, 1e-9) ||
      !near(x[2], -a, 1e-9) || !near(y[2], 0.0, 1e-9) ||
      !near(x[3], -a, 1e-9) || !near(y[3], 0.0, 1e-9) ||
      !near(x[4], 0.0, 1e-9) || !near(y[4], 0.0, 1e-9) ||
      !near(z[4], b, 1e-9) || !near(x[5], 0.0, 1e-9) ||
      !near(y[5], 0.0, 1e-9) || !near(z[5], -b, 1e-9) ||
      !near(x[6], a + 200000.0, 1e-9))
    fail("forward result differs from analytic WGS 84 anchor");
  if (!quiet_nan(x[7]) || !quiet_nan(y[7]) || !quiet_nan(z[7]) ||
      !quiet_nan(x[8]) || !quiet_nan(y[8]) || !quiet_nan(z[8]))
    fail("failed forward rows are not quiet NaNs");
}

static void inverse_contract(void) {
  const double a = 6378137.0;
  const double b = a * sqrt(1.0 - 0.0066943799901413165);
  double x[] = {a, 0.0, -a, 0.0, 0.0, a + 200000.0,
                nextafter(a + 200000.0, INFINITY), 0.0};
  double y[] = {0.0, a, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double z[] = {0.0, 0.0, 0.0, b, -b, 0.0, 0.0, 0.0};
  double longitude[8] = {0}, latitude[8] = {0}, height[8] = {0};
  uint8_t status[8] = {255, 255, 255, 255, 255, 255, 255, 255};
  cugeo_proj_geocentric_io_v1 io = {
      sizeof(io), 0, contiguous(x, 8), contiguous(y, 8), contiguous(z, 8),
      contiguous(longitude, 8), contiguous(latitude, 8),
      contiguous(height, 8), NULL, NULL, statuses(status, 8)};
  cugeo_proj_geocentric_plan_v1 plan =
      make_plan(CUGEO_PROJ_GEOCENTRIC_INVERSE_V1);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error), &error,
        "inverse transform");

  const double expected_longitude[] = {0.0, 90.0, 180.0, 0.0, 0.0, 0.0};
  const double expected_latitude[] = {0.0, 0.0, 0.0, 90.0, -90.0, 0.0};
  const double expected_height[] = {0.0, 0.0, 0.0, 0.0, 0.0, 200000.0};
  for (size_t row = 0; row < 6; ++row) {
    const int pole = expected_latitude[row] == 90.0 ||
                     expected_latitude[row] == -90.0;
    if (status[row] != CUGEO_PROJ_ROW_OK ||
        !(pole ? pole_longitude(longitude[row])
               : near(longitude[row], expected_longitude[row], 1e-12)) ||
        !near(latitude[row], expected_latitude[row], 1e-12) ||
        !near(height[row], expected_height[row], 1e-8))
      fail("inverse result differs from analytic WGS 84 anchor");
  }
  if (status[6] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
      status[7] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN || !quiet_nan(longitude[6]) ||
      !quiet_nan(latitude[6]) || !quiet_nan(height[6]) ||
      !quiet_nan(longitude[7]) || !quiet_nan(latitude[7]) ||
      !quiet_nan(height[7]))
    fail("inverse boundary/degenerate ECEF rows violate the contract");
}

static void polar_axis_contract(void) {
  const double radius_min = 6156752.314245179;
  const double z_max = 6556752.314245179;
  double x[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 6160000.0};
  double y[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0};
  double z[] = {radius_min,
                -radius_min,
                nextafter(radius_min, 0.0),
                nextafter(-radius_min, 0.0),
                z_max,
                -z_max,
                nextafter(z_max, INFINITY),
                nextafter(-z_max, -INFINITY),
                -radius_min,
                radius_min,
                0.0};
  double longitude[11] = {0}, latitude[11] = {0}, height[11] = {0};
  uint8_t status[11];
  memset(status, 255, sizeof(status));
  cugeo_proj_geocentric_io_v1 io = {
      sizeof(io), 0, contiguous(x, 11), contiguous(y, 11), contiguous(z, 11),
      contiguous(longitude, 11), contiguous(latitude, 11),
      contiguous(height, 11), NULL, NULL, statuses(status, 11)};
  cugeo_proj_geocentric_plan_v1 plan =
      make_plan(CUGEO_PROJ_GEOCENTRIC_INVERSE_V1);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error), &error,
        "polar-axis inverse transform");

  const size_t inside[] = {0, 1, 4, 5, 8, 9};
  const double expected_latitude[] = {90.0, -90.0, 90.0, -90.0, -90.0, 90.0};
  const double expected_height[] = {-200000.0, -200000.0, 200000.0,
                                    200000.0,  -200000.0, -200000.0};
  for (size_t index = 0; index < 6; ++index) {
    const size_t row = inside[index];
    if (status[row] != CUGEO_PROJ_ROW_OK ||
        !pole_longitude(longitude[row]) ||
        !near(latitude[row], expected_latitude[index], 1e-12) ||
        !near(height[row], expected_height[index], 1e-8))
      fail("registered polar-axis endpoint is not an inclusive OK row");
  }
  const size_t outside[] = {2, 3, 6, 7, 10};
  for (size_t index = 0; index < 5; ++index) {
    const size_t row = outside[index];
    if (status[row] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
        !quiet_nan(longitude[row]) || !quiet_nan(latitude[row]) ||
        !quiet_nan(height[row]))
      fail("polar-axis row one ulp outside the registered bounds or off the "
           "axis below the equatorial height bound is accepted");
  }
}

static void height_zero_promotion_contract(void) {
  double longitude[] = {0.0, 90.0, NAN, 0.0};
  double latitude[] = {0.0, 0.0, 0.0, 91.0};
  double x[4] = {0}, y[4] = {0}, z[4] = {0};
  uint8_t status[4] = {255, 255, 255, 255};
  cugeo_proj_geocentric_io_v1 io = {
      sizeof(io), 0, contiguous(longitude, 4), contiguous(latitude, 4),
      unused_buffer(), contiguous(x, 4), contiguous(y, 4), contiguous(z, 4),
      NULL, NULL, statuses(status, 4)};
  cugeo_proj_geocentric_plan_v1 plan = make_profile(
      CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1,
      CUGEO_PROJ_GEOCENTRIC_FORWARD_V1, 2);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error), &error,
        "height-zero promotion transform");
  if (plan.source_epsg != 4326 || plan.target_epsg != 4978 ||
      plan.dimensions != 2 || status[0] != CUGEO_PROJ_ROW_OK ||
      status[1] != CUGEO_PROJ_ROW_OK ||
      status[2] != CUGEO_PROJ_ROW_INVALID_INPUT ||
      status[3] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
      !near(x[0], 6378137.0, 1e-9) || !near(y[0], 0.0, 1e-9) ||
      !near(z[0], 0.0, 1e-9) || !near(x[1], 0.0, 1e-9) ||
      !near(y[1], 6378137.0, 1e-9) || !near(z[1], 0.0, 1e-9) ||
      !quiet_nan(x[2]) || !quiet_nan(y[2]) || !quiet_nan(z[2]) ||
      !quiet_nan(x[3]) || !quiet_nan(y[3]) || !quiet_nan(z[3]))
    fail("height-zero promotion violates its 2D-to-3D contract");

  cugeo_proj_geocentric_io_v1 invalid_z = io;
  invalid_z.z = contiguous(z, 4);
  if (cugeo_proj_geocentric_transform_host_v1(&plan, &invalid_z, &error) !=
      CUGEO_PROJ_BUFFER_ERROR)
    fail("height-zero promotion accepted a populated z descriptor");

  cugeo_proj_buffer empty = {sizeof(empty), 0, NULL, 0, 0, sizeof(double), 0};
  cugeo_proj_status_buffer empty_status = {sizeof(empty_status), 0, NULL, 0,
                                        0, sizeof(uint8_t), 0};
  cugeo_proj_geocentric_io_v1 empty_io = {
      sizeof(empty_io), 0, empty, empty, unused_buffer(), empty,
      empty,            empty, NULL,  NULL,            empty_status};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &empty_io, &error),
        &error, "height-zero zero-row transform");
}

static void web_mercator_height_zero_contract(void) {
  const double limit_x = 20037508.342789244;
  const double limit_y = 20037508.342789248;
  double easting[] = {0.0, 0.5 * limit_x, limit_x,
                      nextafter(limit_x, INFINITY), NAN};
  double northing[] = {0.0, 0.0, limit_y, 0.0, 0.0};
  double x[5] = {0}, y[5] = {0}, z[5] = {0};
  uint8_t status[5] = {255, 255, 255, 255, 255};
  cugeo_proj_geocentric_io_v1 io = {
      sizeof(io), 0, contiguous(easting, 5), contiguous(northing, 5),
      unused_buffer(), contiguous(x, 5), contiguous(y, 5), contiguous(z, 5),
      NULL, NULL, statuses(status, 5)};
  cugeo_proj_geocentric_plan_v1 plan = make_profile(
      CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1,
      CUGEO_PROJ_GEOCENTRIC_FORWARD_V1, 2);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error), &error,
        "Web Mercator height-zero transform");
  if (plan.source_epsg != 3857 || plan.target_epsg != 4978 ||
      plan.dimensions != 2 || status[0] != CUGEO_PROJ_ROW_OK ||
      status[1] != CUGEO_PROJ_ROW_OK || status[2] != CUGEO_PROJ_ROW_OK ||
      status[3] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
      status[4] != CUGEO_PROJ_ROW_INVALID_INPUT ||
      !near(x[0], 6378137.0, 1e-9) || !near(y[0], 0.0, 1e-9) ||
      !near(z[0], 0.0, 1e-9) || !near(x[1], 0.0, 1e-8) ||
      !near(y[1], 6378137.0, 1e-8) || !near(z[1], 0.0, 1e-8) ||
      !quiet_nan(x[3]) || !quiet_nan(y[3]) || !quiet_nan(z[3]) ||
      !quiet_nan(x[4]) || !quiet_nan(y[4]) || !quiet_nan(z[4]))
    fail("Web Mercator height-zero profile violates its staged contract");
}

static void utm31n_height_zero_contract(void) {
  double easting[] = {500000.000000001, 448252.0013753649, 1e300,
                      -1e300, NAN};
  double northing[] = {0.0, 5411954.909947274, 0.0, 0.0, 0.0};
  double x[5] = {0}, y[5] = {0}, z[5] = {0};
  uint8_t status[5] = {255, 255, 255, 255, 255};
  cugeo_proj_geocentric_io_v1 io = {
      sizeof(io), 0, contiguous(easting, 5), contiguous(northing, 5),
      unused_buffer(), contiguous(x, 5), contiguous(y, 5), contiguous(z, 5),
      NULL, NULL, statuses(status, 5)};
  cugeo_proj_geocentric_plan_v1 plan = make_profile(
      CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1,
      CUGEO_PROJ_GEOCENTRIC_FORWARD_V1, 2);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error), &error,
        "UTM 31N height-zero transform");
  const double radians = 3.0 * 3.141592653589793238462643383279502884 / 180.0;
  if (plan.source_epsg != 32631 || plan.target_epsg != 4978 ||
      plan.dimensions != 2 || status[0] != CUGEO_PROJ_ROW_OK ||
      status[1] != CUGEO_PROJ_ROW_OK ||
      status[2] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
      status[3] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
      status[4] != CUGEO_PROJ_ROW_INVALID_INPUT ||
      !near(x[0], 6378137.0 * cos(radians), 1e-8) ||
      !near(y[0], 6378137.0 * sin(radians), 1e-8) ||
      !near(z[0], 0.0, 1e-9) || !quiet_nan(x[2]) ||
      !quiet_nan(y[2]) || !quiet_nan(z[2]) || !quiet_nan(x[3]) ||
      !quiet_nan(y[3]) || !quiet_nan(z[3]) || !quiet_nan(x[4]) ||
      !quiet_nan(y[4]) || !quiet_nan(z[4]))
    fail("UTM 31N height-zero profile violates its staged domain contract");
}

struct aos_row {
  double x;
  double y;
  double z;
  double untouched;
};

static void layout_contract(void) {
  struct aos_row rows[] = {{0.0, 0.0, 0.0, 11.0},
                           {90.0, 0.0, 0.0, 12.0}};
  uint8_t status[2] = {255, 255};
  cugeo_proj_buffer x = buffer(rows, sizeof(rows), offsetof(struct aos_row, x),
                            sizeof(struct aos_row), 2);
  cugeo_proj_buffer y = buffer(rows, sizeof(rows), offsetof(struct aos_row, y),
                            sizeof(struct aos_row), 2);
  cugeo_proj_buffer z = buffer(rows, sizeof(rows), offsetof(struct aos_row, z),
                            sizeof(struct aos_row), 2);
  cugeo_proj_geocentric_io_v1 io = {sizeof(io), 0, x, y, z, x, y, z,
                                  NULL, NULL, statuses(status, 2)};
  cugeo_proj_geocentric_plan_v1 plan =
      make_plan(CUGEO_PROJ_GEOCENTRIC_FORWARD_V1);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &io, &error), &error,
        "strided exact in-place transform");
  if (status[0] != CUGEO_PROJ_ROW_OK || status[1] != CUGEO_PROJ_ROW_OK ||
      !near(rows[0].x, 6378137.0, 1e-9) ||
      !near(rows[1].y, 6378137.0, 1e-9) || rows[0].untouched != 11.0 ||
      rows[1].untouched != 12.0)
    fail("strided exact in-place execution changed unrelated storage");

  double overlap_storage[] = {0.0, 1.0, 2.0};
  double input_y[] = {0.0, 0.0};
  double input_z[] = {0.0, 0.0};
  double output_y[] = {-7.0, -7.0};
  double output_z[] = {-8.0, -8.0};
  uint8_t overlap_status[] = {42, 42};
  cugeo_proj_geocentric_io_v1 overlap = {
      sizeof(overlap), 0,
      buffer(overlap_storage, sizeof(overlap_storage), 0, sizeof(double), 2),
      contiguous(input_y, 2), contiguous(input_z, 2),
      buffer(overlap_storage, sizeof(overlap_storage), sizeof(double),
             sizeof(double), 2),
      contiguous(output_y, 2), contiguous(output_z, 2), NULL, NULL,
      statuses(overlap_status, 2)};
  if (cugeo_proj_geocentric_transform_host_v1(&plan, &overlap, &error) !=
          CUGEO_PROJ_BUFFER_ERROR ||
      output_y[0] != -7.0 || output_z[0] != -8.0 ||
      overlap_status[0] != 42)
    fail("partial overlap was not rejected before output mutation");

  cugeo_proj_buffer empty = buffer(NULL, 0, 0, sizeof(double), 0);
  cugeo_proj_status_buffer empty_status = {sizeof(empty_status), 0, NULL, 0,
                                        0, sizeof(uint8_t), 0};
  cugeo_proj_geocentric_io_v1 zero = {sizeof(zero), 0, empty, empty, empty,
                                    empty, empty, empty, NULL, NULL,
                                    empty_status};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &zero, &error), &error,
        "zero-row transform");
}

static void explain_contract(void) {
  cugeo_proj_geocentric_plan_v1 plan =
      make_plan(CUGEO_PROJ_GEOCENTRIC_FORWARD_V1);
  cugeo_proj_error error = {sizeof(error), 0, {0}};
  size_t required = 0;
  check(cugeo_proj_geocentric_plan_explain_v1(&plan, NULL, 0, &required, &error),
        &error, "explain size query");
  char *record = (char *)malloc(required);
  if (record == NULL) fail("could not allocate explain record");
  check(cugeo_proj_geocentric_plan_explain_v1(&plan, record, required, &required,
                                            &error),
        &error, "explain record");
  if (strstr(record, "cugeo.proj.geocentric-plan.v1") == NULL ||
      strstr(record, "EPSG:4979") == NULL ||
      strstr(record, "EPSG:4978") == NULL ||
      strstr(record, "EPSG:9602") == NULL ||
      strstr(record, "semantic_fingerprint") == NULL)
    fail("explain record omits operation identity");
  free(record);
}

int main(void) {
  forward_contract();
  inverse_contract();
  polar_axis_contract();
  height_zero_promotion_contract();
  web_mercator_height_zero_contract();
  utm31n_height_zero_contract();
  layout_contract();
  explain_contract();
  puts("PASS native geocentric C ABI and hard-case host contract");
  return 0;
}
