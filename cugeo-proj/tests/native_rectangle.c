// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Merge-tier C ABI checks; identity coordinates are the independent model. */
#include <cugeo/proj/resolution.h>

#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

static size_t checks;

static void require(int condition, const char *contract) {
  ++checks;
  if (!condition) {
    fprintf(stderr, "rectangle contract failed: %s\n", contract);
    exit(1);
  }
}

static cugeo_proj_error error_value(void) {
  cugeo_proj_error error = {0};
  error.abi_size = sizeof(error);
  return error;
}

static cugeo_proj_host_transform *host(const char *request, uint32_t order) {
  cugeo_proj_error error = error_value();
  cugeo_proj_resolution *selected = NULL;
  require(cugeo_proj_resolution_create(request, 0, 0, NULL,  &selected, &error) == CUGEO_PROJ_SUCCESS,
          "resolution succeeds");
  cugeo_proj_host_transform *result = NULL;
  require(cugeo_proj_host_transform_create(selected, order, 0, 0, NULL,  &result, &error) ==
              CUGEO_PROJ_SUCCESS,
          "prepare the selected host executor");
  cugeo_proj_resolution_release(selected);
  return result;
}

static cugeo_proj_buffer buffer(void *data, size_t stride, size_t count) {
  cugeo_proj_buffer result = {sizeof(result), 0, data, stride * count, 0, stride, count};
  return result;
}

static cugeo_proj_status_buffer status_buffer(uint8_t *data, size_t count) {
  cugeo_proj_status_buffer result = {sizeof(result), 0, data, count, 0, 1, count};
  return result;
}

int main(void) {
  cugeo_proj_error error = error_value();
  cugeo_proj_host_transform *identity = host(
      "{\"source\":\"EPSG:4326\",\"target\":\"EPSG:4326\"}",
      CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY);
  require(cugeo_proj_host_transform_certify_rectangle(identity, 3, 45, 4, 46, &error) ==
              CUGEO_PROJ_SUCCESS && error.code == CUGEO_PROJ_SUCCESS,
          "borrowed host handle outlives its resolution");
  require(cugeo_proj_host_transform_certify_rectangle(identity, 3, 45, 3, 45, NULL) ==
              CUGEO_PROJ_SUCCESS,
          "point rectangles and absent error output are supported");
  require(cugeo_proj_host_transform_certify_rectangle(identity, 3, 45, 4, 90, &error) ==
              CUGEO_PROJ_UNSUPPORTED && error.code == CUGEO_PROJ_UNSUPPORTED,
          "a pole is an unproved chart, code 2");
  require(cugeo_proj_host_transform_certify_rectangle(identity, 4, 45, 3, 46, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT && error.code == CUGEO_PROJ_INVALID_ARGUMENT,
          "reversed bounds are invalid, code 1");
  require(cugeo_proj_host_transform_certify_rectangle(identity, 3, NAN, 4, 46, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT,
          "nonfinite bounds are invalid");
  require(cugeo_proj_host_transform_certify_rectangle(NULL, 3, 45, 4, 46, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT,
          "a null borrowed handle is invalid");

#if defined(__x86_64__)
  const unsigned saved_mxcsr = _mm_getcsr();
  /* MXCSR bit 15 flushes results; bit 6 zeros subnormal operands. */
  const unsigned modes[] = {0, 0x8000, 0x0040, 0x8040};
  const struct {
    double bounds[4];
    cugeo_proj_error_code expected;
  } arithmetic_cases[] = {
      {{3, 45, 4, 46}, CUGEO_PROJ_SUCCESS},
      {{0.0, 45, -0.0, 46}, CUGEO_PROJ_SUCCESS},
      {{-0.0, 45, 0.0, 46}, CUGEO_PROJ_SUCCESS},
      {{0.0, 45, 0.0, 46}, CUGEO_PROJ_SUCCESS},
      {{-0.0, 45, -0.0, 46}, CUGEO_PROJ_SUCCESS},
      {{4, 45, 3, 46}, CUGEO_PROJ_INVALID_ARGUMENT},
      {{DBL_TRUE_MIN, 45, 0, 46}, CUGEO_PROJ_INVALID_ARGUMENT},
      {{0, 45, -DBL_TRUE_MIN, 46}, CUGEO_PROJ_INVALID_ARGUMENT},
      {{DBL_MIN / 4, 45, DBL_MIN / 8, 46}, CUGEO_PROJ_INVALID_ARGUMENT},
      {{-DBL_MIN / 8, 45, -DBL_MIN / 4, 46}, CUGEO_PROJ_INVALID_ARGUMENT},
      {{3, DBL_TRUE_MIN, 4, 0}, CUGEO_PROJ_INVALID_ARGUMENT},
      {{3, 0, 4, -DBL_TRUE_MIN}, CUGEO_PROJ_INVALID_ARGUMENT},
      {{3, DBL_MIN / 4, 4, DBL_MIN / 8}, CUGEO_PROJ_INVALID_ARGUMENT},
  };
  for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
    for (size_t j = 0; j < sizeof(arithmetic_cases) / sizeof(arithmetic_cases[0]); ++j) {
      const unsigned requested = (saved_mxcsr & ~0x8040u) | modes[i];
      const double *bounds = arithmetic_cases[j].bounds;
      _mm_setcsr(requested);
      const cugeo_proj_error_code code = cugeo_proj_host_transform_certify_rectangle(
          identity, bounds[0], bounds[1], bounds[2], bounds[3], &error);
      const unsigned library_control = _mm_getcsr();
      _mm_setcsr(saved_mxcsr);
      const cugeo_proj_error_code expected =
          arithmetic_cases[j].expected == CUGEO_PROJ_SUCCESS && modes[i] != 0
              ? CUGEO_PROJ_UNSUPPORTED : arithmetic_cases[j].expected;
      require(code == expected && error.code == expected,
              "finite bounds validation and arithmetic environment return exact codes");
      /* Exception status bits 0..5 may change during the query. */
      require((library_control & 0xffc0u) == (requested & 0xffc0u),
              "the query preserves floating-point control bits");
    }
  }
#endif

  double x[] = {3, 4, 4, 3}, y[] = {45, 45, 46, 46};
  double ox[4], oy[4];
  uint8_t status[4], causes[4];
  cugeo_proj_status_buffer failure_causes = status_buffer(causes, 4);
  cugeo_proj_transform_io_3d io = {0};
  io.abi_size = sizeof(io);
  io.x = buffer(x, sizeof(x[0]), 4);
  io.y = buffer(y, sizeof(y[0]), 4);
  io.out_x = buffer(ox, sizeof(ox[0]), 4);
  io.out_y = buffer(oy, sizeof(oy[0]), 4);
  io.status = status_buffer(status, 4);
  io.failure_causes = &failure_causes;
  require(cugeo_proj_host_transform_3d(identity, &io, 0, 0, NULL,  &error) == CUGEO_PROJ_SUCCESS,
          "queries leave the executor usable");
  for (size_t i = 0; i < 4; ++i) {
    require(ox[i] == x[i] && oy[i] == y[i] && status[i] == CUGEO_PROJ_ROW_OK &&
                causes[i] == CUGEO_PROJ_ROW_FAILURE_NONE,
            "identity coordinates, statuses and causes remain exact");
  }
  cugeo_proj_host_transform *derived = (cugeo_proj_host_transform *)(uintptr_t)1;
  require(cugeo_proj_host_transform_create_inverse(NULL, 0, 0, NULL,  &derived, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT && derived == NULL,
          "null inverse source clears the output handle");
  require(cugeo_proj_host_transform_create_inverse(identity, 0, 0, NULL,  NULL, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT,
          "null inverse output is invalid");
  cugeo_proj_error malformed = {0};
  derived = (cugeo_proj_host_transform *)(uintptr_t)1;
  require(cugeo_proj_host_transform_create_inverse(identity, 0, 0, NULL,  &derived, &malformed) ==
              CUGEO_PROJ_INVALID_ARGUMENT && derived == NULL,
          "invalid error size still clears a writable output handle");
  require(cugeo_proj_host_transform_create_inverse(identity, 0, 0, NULL,  &derived, &error) ==
              CUGEO_PROJ_SUCCESS && derived != NULL && error.code == CUGEO_PROJ_SUCCESS,
          "derive the retained selected operation");
  cugeo_proj_host_transform_release(identity);
  require(cugeo_proj_host_transform_certify_rectangle(derived, 3, 45, 4, 46, &error) ==
              CUGEO_PROJ_SUCCESS,
          "inverse certificate outlives the original host and resolution");
  require(cugeo_proj_host_transform_3d(derived, &io, 0, 0, NULL,  &error) == CUGEO_PROJ_SUCCESS,
          "inverse execution outlives the original host and resolution");
  for (size_t i = 0; i < 4; ++i) {
    require(ox[i] == x[i] && oy[i] == y[i] && status[i] == CUGEO_PROJ_ROW_OK && causes[i] == 0,
            "selected identity inverse returns the independent input model");
  }
  cugeo_proj_host_transform *twice = NULL;
  require(cugeo_proj_host_transform_create_inverse(derived, 0, 0, NULL,  &twice, NULL) == CUGEO_PROJ_SUCCESS,
          "inverse construction accepts absent error output");
  cugeo_proj_host_transform_release(derived);
  cugeo_proj_host_transform_release(twice);

  cugeo_proj_host_transform *native = host(
      "{\"source\":\"EPSG:4326\",\"target\":\"EPSG:4326\"}",
      CUGEO_PROJ_AXIS_ORDER_NATIVE);
  require(cugeo_proj_host_transform_certify_rectangle(native, 45, 120, 46, 121, &error) ==
              CUGEO_PROJ_SUCCESS,
          "native latitude/longitude axes are retained");
  cugeo_proj_host_transform_release(native);
  cugeo_proj_host_transform *three = host(
      "{\"source\":\"EPSG:4979\",\"target\":\"EPSG:4979\"}",
      CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY);
  require(cugeo_proj_host_transform_certify_rectangle(three, 3, 45, 4, 46, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT,
          "a 2D query cannot erase the executor's third dimension");
  derived = (cugeo_proj_host_transform *)(uintptr_t)1;
  require(cugeo_proj_host_transform_create_inverse(three, 0, 0, NULL,  &derived, &error) ==
              CUGEO_PROJ_UNSUPPORTED && derived == NULL && error.code == CUGEO_PROJ_UNSUPPORTED,
          "unsupported inverse dimensions clear the output handle");
  cugeo_proj_host_transform_release(three);
  cugeo_proj_host_transform *inverse = host(
      "{\"source\":\"EPSG:32631\",\"target\":\"EPSG:4326\"}",
      CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY);
  require(cugeo_proj_host_transform_certify_rectangle(
              inverse, 400000, 4000000, 600000, 6000000, &error) == CUGEO_PROJ_SUCCESS,
          "regular nonlinear inverse UTM rectangles have a whole-domain proof");
  require(cugeo_proj_host_transform_certify_rectangle(
              inverse, 400000, 9900000, 600000, 10100000, &error) == CUGEO_PROJ_UNSUPPORTED,
          "finite boundary rows cannot certify a pole-enclosing rectangle");
  cugeo_proj_host_transform_release(inverse);
  const struct {
    const char *request;
    double bounds[4];
    cugeo_proj_error_code expected;
  } domains[] = {
      {"{\"source\":\"EPSG:32731\",\"target\":\"EPSG:4326\"}",
       {400000, -100000, 600000, 100000}, CUGEO_PROJ_UNSUPPORTED},
      {"{\"source\":\"EPSG:32731\",\"target\":\"EPSG:4326\"}",
       {400000, 9900000, 600000, 10100000}, CUGEO_PROJ_SUCCESS},
      {"{\"source\":\"EPSG:32660\",\"target\":\"EPSG:4326\"}",
       {500000, 7000000, 650000, 8000000}, CUGEO_PROJ_UNSUPPORTED},
      {"{\"source\":\"EPSG:32760\",\"target\":\"EPSG:4326\"}",
       {500000, 2000000, 650000, 3000000}, CUGEO_PROJ_UNSUPPORTED},
  };
  for (size_t i = 0; i < sizeof(domains) / sizeof(domains[0]); ++i) {
    cugeo_proj_host_transform *executor =
        host(domains[i].request, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY);
    const double *bounds = domains[i].bounds;
    require(cugeo_proj_host_transform_certify_rectangle(
                executor, bounds[0], bounds[1], bounds[2], bounds[3], &error) ==
                    domains[i].expected && error.code == domains[i].expected,
            "southern false northing and high-latitude longitude branch bounds");
    cugeo_proj_host_transform_release(executor);
  }
  printf("native rectangle: %zu checks\n", checks);
  return 0;
}
