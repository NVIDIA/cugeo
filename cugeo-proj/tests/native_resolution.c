// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/resolution.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROWS 4

static cugeo_proj_error new_error(void) {
  cugeo_proj_error error;
  memset(&error, 0, sizeof(error));
  error.abi_size = sizeof(error);
  return error;
}

static void require(int condition, const char *what) {
  if (!condition) {
    fprintf(stderr, "native resolution test failed: %s\n", what);
    exit(1);
  }
}

static void require_success(cugeo_proj_error_code code, const cugeo_proj_error *error,
                            const char *what) {
  if (code != CUGEO_PROJ_SUCCESS) {
    fprintf(stderr, "%s: %u %s\n", what, (unsigned)code, error->message);
    exit(1);
  }
}

static cugeo_proj_buffer buffer(double *values) {
  cugeo_proj_buffer value = {sizeof(cugeo_proj_buffer), 0, values,
                          ROWS * sizeof(double), 0, sizeof(double), ROWS};
  return value;
}

static char *string_call(cugeo_proj_error_code (*call)(const cugeo_proj_resolution *,
                                                     char *, size_t, size_t *,
                                                     cugeo_proj_error *),
                         const cugeo_proj_resolution *resolution) {
  cugeo_proj_error error = new_error();
  size_t required = 0;
  require_success(call(resolution, NULL, 0, &required, &error), &error,
                  "string size");
  char *text = malloc(required);
  require(text != NULL, "allocation");
  require_success(call(resolution, text, required, &required, &error), &error,
                  "string");
  return text;
}

static void preparation_controls(void) {
  const size_t capacity = 8u << 20;
  size_t compared_rows = 0;
  char request[] = "{\"source\":\"EPSG:4326\",\"target\":\"EPSG:3857\"}";
  struct {
    uint64_t leading;
    cugeo_proj_preparation_info facts;
    uint64_t trailing;
  } guarded = {0};
  guarded.leading = UINT64_C(0xa5319549fe71c083);
  guarded.trailing = UINT64_C(0x73dc91a85f04b263);
  guarded.facts.abi_size = sizeof(guarded.facts);
  cugeo_proj_error error = new_error();
  cugeo_proj_resolution *selected = NULL;
  for (unsigned overlap = 0; overlap < 2; ++overlap) {
    require(cugeo_proj_resolution_create(request, overlap ? capacity : 1,
                overlap ? capacity : 0, &guarded.facts, &selected, &error) ==
                CUGEO_PROJ_RESOURCE_LIMIT,
            "resolution refuses exhausted preparation before publishing a handle");
    require(selected == NULL && guarded.facts.admitted == 0 &&
                guarded.facts.retained_bytes == SIZE_MAX,
            "failed resolution preparation has no admitted retained facts");
  }
  size_t retained = 37;
  require_success(cugeo_proj_resolution_create(request, capacity, retained,
                      &guarded.facts, &selected, &error), &error,
                  "bounded resolution");
  require(guarded.facts.admitted == 1 && guarded.facts.retained_bytes > retained &&
              guarded.facts.peak_bytes >= guarded.facts.retained_bytes &&
              guarded.facts.peak_bytes <= capacity &&
              guarded.facts.borrowed_input_bytes == sizeof(request),
          "resolution reports admitted owned and complete borrowed text storage");
  retained = guarded.facts.retained_bytes;
  memset(request, 'x', sizeof(request) - 1);
  uint32_t executor = UINT32_MAX;
  require(cugeo_proj_resolution_executor(selected, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
              1, retained, &guarded.facts, &executor, &error) == CUGEO_PROJ_RESOURCE_LIMIT &&
              executor == UINT32_MAX,
          "failed executor admission preserves its output");
  require_success(cugeo_proj_resolution_executor(selected, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                      capacity, retained, &guarded.facts, &executor, &error),
                  &error, "bounded executor query");
  require(executor == CUGEO_PROJ_EXECUTOR_PROJECTION_PLAN &&
              guarded.facts.admitted == 1 && guarded.facts.retained_bytes == retained &&
              guarded.facts.peak_bytes <= capacity,
          "a query releases trial preparation and preserves selection after input mutation");
  cugeo_proj_plan *projection = NULL;
  require(cugeo_proj_plan_create_resolution(selected, 1, retained, &guarded.facts,
              &projection, &error) == CUGEO_PROJ_RESOURCE_LIMIT && projection == NULL,
          "selected projection refuses insufficient preparation");
  require_success(cugeo_proj_plan_create_resolution(selected, capacity, retained,
                      &guarded.facts, &projection, &error), &error,
                  "bounded selected projection");
  require(guarded.facts.admitted == 1 && guarded.facts.retained_bytes > retained &&
              guarded.facts.peak_bytes <= capacity,
          "selected projection carries retained and peak facts");
  retained = guarded.facts.retained_bytes;
  cugeo_proj_host_transform *host = NULL;
  require(cugeo_proj_host_transform_create(selected, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
              1, retained, &guarded.facts, &host, &error) == CUGEO_PROJ_RESOURCE_LIMIT && host == NULL,
          "selected host refuses insufficient preparation");
  require_success(cugeo_proj_host_transform_create(selected, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                      capacity, retained, &guarded.facts, &host, &error), &error,
                  "bounded selected host");
  require(guarded.facts.admitted == 1 && guarded.facts.retained_bytes > retained &&
              guarded.facts.peak_bytes <= capacity,
          "selected host carries retained and peak facts");
  retained = guarded.facts.retained_bytes;
  cugeo_proj_host_transform *inverse = NULL;
  require(cugeo_proj_host_transform_create_inverse(host, 1, retained, &guarded.facts,
              &inverse, &error) == CUGEO_PROJ_RESOURCE_LIMIT && inverse == NULL,
          "retained inverse refuses insufficient preparation");
  require_success(cugeo_proj_host_transform_create_inverse(host, capacity, retained,
                      &guarded.facts, &inverse, &error), &error, "bounded retained inverse");
  require(guarded.facts.admitted == 1 && guarded.facts.retained_bytes > retained &&
              guarded.facts.peak_bytes <= capacity &&
              guarded.facts.external_retained_bytes != SIZE_MAX &&
              guarded.facts.external_retained_bytes > 0,
          "inverse distinguishes its new storage from the retained shared selection");
  cugeo_proj_resolution_release(selected);
  double x[ROWS] = {0, 1, -4, NAN};
  double y[ROWS] = {0, 2, 20, 3};
  double out_x[ROWS], out_y[ROWS];
  uint8_t status[ROWS];
  uint8_t validity_bits = 0x0f, output_bits = 0xa0;
  cugeo_proj_bitmap validity = {sizeof(validity), 0, &validity_bits, 1, 0, ROWS};
  cugeo_proj_bitmap output_validity = {sizeof(output_validity), 0, &output_bits, 1, 0, ROWS};
  cugeo_proj_transform_io io = {sizeof(io), 0, buffer(x), buffer(y), buffer(out_x), buffer(out_y),
      &validity, &output_validity, {sizeof(cugeo_proj_status_buffer), 0, status, ROWS, 0, 1, ROWS}, NULL};
  const double radius = 6378137.0, radians = acos(-1.0) / 180.0;
  for (unsigned route = 0; route < 2; ++route) {
    cugeo_proj_transform_io_3d spatial = {sizeof(spatial), 0, io.x, io.y, {0},
        io.out_x, io.out_y, {0}, io.input_validity, io.output_validity, io.status, NULL};
    cugeo_proj_error_code code = route == 0
        ? cugeo_proj_transform_host(projection, &io, capacity, 0, &guarded.facts, &error)
        : cugeo_proj_host_transform_3d(host, &spatial, capacity, 0, &guarded.facts, &error);
    require_success(code, &error, "bounded coordinate execution after resolution release");
    require(guarded.facts.admitted == 1 && guarded.facts.retained_bytes == 0 &&
                guarded.facts.peak_bytes > 1 && guarded.facts.peak_bytes <= capacity,
            "host working storage is admitted separately from retained preparation");
    const size_t insufficient = guarded.facts.peak_bytes - 1;
    for (unsigned refusal = 0; refusal < 2; ++refusal) {
      for (size_t row = 0; row < ROWS; ++row) {
        out_x[row] = 313.0;
        out_y[row] = -719.0;
        status[row] = 253;
      }
      output_bits = 0xa0;
      const size_t budget = refusal == 0 ? 1 : insufficient;
      code = route == 0
          ? cugeo_proj_transform_host(projection, &io, budget, 0, &guarded.facts, &error)
          : cugeo_proj_host_transform_3d(host, &spatial, budget, 0, &guarded.facts, &error);
      require(code == CUGEO_PROJ_RESOURCE_LIMIT && guarded.facts.admitted == 0 &&
                  guarded.facts.retained_bytes == SIZE_MAX,
              "insufficient host workspace refuses through resource13");
      for (size_t row = 0; row < ROWS; ++row) {
        require(out_x[row] == 313.0 && out_y[row] == -719.0 && status[row] == 253,
                "working storage refusal precedes coordinate and status writes");
      }
      require(output_bits == 0xa0, "working storage refusal preserves the whole validity byte");
    }
    code = route == 0
        ? cugeo_proj_transform_host(projection, &io, capacity, 0, &guarded.facts, &error)
        : cugeo_proj_host_transform_3d(host, &spatial, capacity, 0, &guarded.facts, &error);
    require_success(code, &error, "restored bounded host workspace");
    for (size_t row = 0; row < ROWS; ++row) {
      if (row == ROWS - 1) {
        require(status[row] == CUGEO_PROJ_ROW_INVALID_INPUT && isnan(out_x[row]) && isnan(out_y[row]),
                "bounded construction preserves invalid-row status and both NaNs");
      } else {
        const double expected_x = radius * x[row] * radians;
        const double expected_y = radius * log(tan(acos(-1.0) / 4.0 + y[row] * radians / 2.0));
        require(status[row] == CUGEO_PROJ_ROW_OK && fabs(out_x[row] - expected_x) <= 1e-6 &&
                    fabs(out_y[row] - expected_y) <= 1e-6,
                "bounded transforms match independent spherical Mercator equations");
      }
      ++compared_rows;
    }
    require(output_bits == 0xaf, "bounded transform preserves unrelated validity bits");
  }
  cugeo_proj_host_transform_release(host);
  cugeo_proj_plan_release(projection);
  double recovered_x[ROWS], recovered_y[ROWS];
  cugeo_proj_transform_io_3d back = {sizeof(back), 0, buffer(out_x), buffer(out_y), {0},
      buffer(recovered_x), buffer(recovered_y), {0}, NULL, NULL,
      {sizeof(cugeo_proj_status_buffer), 0, status, ROWS, 0, 1, ROWS}, NULL};
  require_success(cugeo_proj_host_transform_3d(inverse, &back, 0, 0, NULL,  &error), &error,
                  "inverse outlives forward and resolution");
  for (size_t row = 0; row < ROWS; ++row) {
    if (row == ROWS - 1) {
      require(status[row] == CUGEO_PROJ_ROW_INVALID_INPUT && isnan(recovered_x[row]) && isnan(recovered_y[row]),
              "inverse preserves invalid-row status and both NaNs");
    } else {
      require(status[row] == CUGEO_PROJ_ROW_OK && fabs(recovered_x[row] - x[row]) <= 1e-12 &&
                  fabs(recovered_y[row] - y[row]) <= 1e-12,
              "retained inverse recovers independently specified longitude and latitude");
    }
    ++compared_rows;
  }
  cugeo_proj_host_transform_release(inverse);
  require(guarded.leading == UINT64_C(0xa5319549fe71c083) &&
              guarded.trailing == UINT64_C(0x73dc91a85f04b263),
          "preparation facts preserve both ABI canaries");
  require(compared_rows != 0, "nonempty preparation value comparisons");
  printf("preparation controls: compared_rows=%zu, failures=0\n", compared_rows);
}

int main(void) {
  require(cugeo_proj_abi_version() == CUGEO_PROJ_ABI_VERSION, "matching native ABI");
  preparation_controls();
  cugeo_proj_error error = new_error();
  cugeo_proj_resolution *resolution = NULL;
  require(cugeo_proj_resolution_create("{\"source\": 1}", 0, 0, NULL,  &resolution, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT,
          "malformed request is an invalid argument");

  error = new_error();
  require_success(
      cugeo_proj_resolution_create(
          "{\"source\": \"EPSG:4979\", \"target\": \"EPSG:4978\"}", 0, 0, NULL,
          &resolution, &error),
      &error, "resolve");

  char *explain = string_call(cugeo_proj_resolution_explain, resolution);
  require(strstr(explain, "\"drift\":[]") != NULL, "explain reports drift");
  require(strstr(explain, "\"not_required\"") != NULL,
          "explain reports the epoch choice");
  free(explain);

  char *record = string_call(cugeo_proj_resolution_record, resolution);
  cugeo_proj_resolution *loaded = NULL;
  require_success(
      cugeo_proj_resolution_load_record(record, NULL, &loaded, &error), &error,
      "load record");
  free(record);
  cugeo_proj_resolution_release(loaded);

  uint32_t dimensions = 0;
  require_success(cugeo_proj_resolution_dimensions(resolution, &dimensions, &error),
                  &error, "dimensions");
  require(dimensions == 3, "a geographic 3D to geocentric pair is 3D");
  cugeo_proj_plan *plan = NULL;
  require(cugeo_proj_plan_create_resolution(resolution, 0, 0, NULL,  &plan, &error) ==
                  CUGEO_PROJ_UNSUPPORTED &&
              plan == NULL,
          "a 3D resolution has no projection plan");

  cugeo_proj_resolution *projection = NULL;
  error = new_error();
  require_success(
      cugeo_proj_resolution_create(
          "{\"source\": \"EPSG:4326\", \"target\": \"EPSG:32631\"}", 0, 0, NULL,
          &projection, &error),
      &error, "resolve projection");
  require_success(cugeo_proj_resolution_dimensions(projection, &dimensions, &error),
                  &error, "projection dimensions");
  require(dimensions == 2, "a projection pair is 2D");
  uint32_t executor = 0;
  require_success(cugeo_proj_resolution_executor(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, 0, 0, NULL,
                                              &executor, &error),
                  &error, "3D executor");
  require(executor == CUGEO_PROJ_EXECUTOR_ROUTE, "a 3D pair executes as a route");
  require_success(cugeo_proj_resolution_executor(projection, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, 0, 0, NULL,
                                              &executor, &error),
                  &error, "projection executor");
  require(executor == CUGEO_PROJ_EXECUTOR_PROJECTION_PLAN,
          "a registered projection pair executes as a projection plan");
  require_success(cugeo_proj_resolution_executor(projection, CUGEO_PROJ_AXIS_ORDER_NATIVE, 0, 0, NULL,
                                              &executor, &error),
                  &error, "native-order projection executor");
  require(executor == CUGEO_PROJ_EXECUTOR_ROUTE,
          "a projection pair in native order executes as a route");
  require(cugeo_proj_resolution_executor(projection, 2, 0, 0, NULL,  &executor, &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT,
          "an unknown axis order is an invalid argument");
  require_success(cugeo_proj_plan_create_resolution(projection, 0, 0, NULL,  &plan, &error),
                  &error, "projection plan from resolution");
  cugeo_proj_plan_release(plan);
  cugeo_proj_resolution_release(projection);

  cugeo_proj_resolution *datum = NULL;
  error = new_error();
  require_success(
      cugeo_proj_resolution_create(
          "{\"source\": \"EPSG:28992\", \"target\": \"EPSG:4326\"}", 0, 0, NULL,  &datum,
          &error),
      &error, "resolve a datum and projection pair");
  require_success(cugeo_proj_resolution_executor(datum, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, 0, 0, NULL,
                                              &executor, &error),
                  &error, "datum executor");
  require(executor == CUGEO_PROJ_EXECUTOR_ROUTE, "a datum and projection pair is a route");
  cugeo_proj_host_transform *datum_host = NULL;
  require_success(cugeo_proj_host_transform_create(datum, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, 0, 0, NULL,
                                                &datum_host, &error),
                  &error, "prepare a 2D host route");
  double easting[ROWS] = {155000.0, 3000000.0, NAN, 155000.0};
  double northing[ROWS] = {463000.0, 463000.0, 463000.0, 463000.0};
  double longitude[ROWS], latitude[ROWS];
  uint8_t datum_status[ROWS];
  uint8_t datum_causes[ROWS];
  double unused[ROWS] = {0.0, 0.0, 0.0, 0.0};
  cugeo_proj_status_buffer datum_cause_buffer = {
      sizeof(cugeo_proj_status_buffer), 0, datum_causes, ROWS, 0, 1, ROWS};
  cugeo_proj_transform_io_3d planar = {
      sizeof(cugeo_proj_transform_io_3d),
      0,
      buffer(easting),
      buffer(northing),
      {0},
      buffer(longitude),
      buffer(latitude),
      {0},
      NULL,
      NULL,
      {sizeof(cugeo_proj_status_buffer), 0, datum_status, ROWS, 0, 1, ROWS},
      &datum_cause_buffer};
  require_success(cugeo_proj_host_transform_3d(datum_host, &planar, 0, 0, NULL,  &error), &error,
                  "2D host route");
  require(datum_status[0] == CUGEO_PROJ_ROW_OK && fabs(longitude[0] - 5.387) < 0.01 &&
              fabs(latitude[0] - 52.156) < 0.01,
          "the RD origin maps near Amersfoort");
  require(datum_status[1] == CUGEO_PROJ_ROW_OUT_OF_DOMAIN && isnan(longitude[1]) &&
              datum_causes[1] == CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS,
          "a row outside the projection's implementation limits fails with that cause");
  require(datum_status[2] == CUGEO_PROJ_ROW_INVALID_INPUT, "NaN is invalid input");
  planar.z = buffer(unused);
  require(cugeo_proj_host_transform_3d(datum_host, &planar, 0, 0, NULL,  &error) ==
              CUGEO_PROJ_INVALID_ARGUMENT,
          "a 2D route rejects a height buffer");
  cugeo_proj_host_transform_release(datum_host);
  cugeo_proj_resolution_release(datum);

  cugeo_proj_host_transform *transform = NULL;
  require_success(cugeo_proj_host_transform_create(
                      resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, 0, 0, NULL,  &transform,
                      &error),
                  &error, "prepare host transform");

  double x[ROWS] = {0.0, 0.0, 0.0, 0.0};
  double y[ROWS] = {0.0, 90.0, 0.0, 0.0};
  double z[ROWS] = {0.0, 0.0, 0.0, NAN};
  double out_x[ROWS], out_y[ROWS], out_z[ROWS];
  uint8_t validity_bits = 0x0b;
  uint8_t output_bits = 0;
  uint8_t status[ROWS];
  uint8_t causes[ROWS];
  cugeo_proj_bitmap validity = {sizeof(cugeo_proj_bitmap), 0, &validity_bits, 1, 0,
                             ROWS};
  cugeo_proj_bitmap output_validity = {sizeof(cugeo_proj_bitmap), 0, &output_bits, 1,
                                    0, ROWS};
  cugeo_proj_transform_io_3d io = {
      sizeof(cugeo_proj_transform_io_3d),
      0,
      buffer(x),
      buffer(y),
      buffer(z),
      buffer(out_x),
      buffer(out_y),
      buffer(out_z),
      &validity,
      &output_validity,
      {sizeof(cugeo_proj_status_buffer), 0, status, ROWS, 0, 1, ROWS},
      NULL};
  cugeo_proj_status_buffer cause_buffer = {
      sizeof(cugeo_proj_status_buffer), 0, causes, ROWS, 0, 1, ROWS};
  io.failure_causes = &cause_buffer;
  require_success(cugeo_proj_host_transform_3d(transform, &io, 0, 0, NULL,  &error), &error,
                  "host transform");

  const double a = 6378137.0;
  const double b = a * (1.0 - 1.0 / 298.257223563);
  require(status[0] == CUGEO_PROJ_ROW_OK && fabs(out_x[0] - a) <= 1e-6 &&
              fabs(out_y[0]) <= 1e-6 && fabs(out_z[0]) <= 1e-6,
          "equator and prime meridian map to the semi-major axis");
  require(status[1] == CUGEO_PROJ_ROW_OK && fabs(out_x[1]) <= 1e-6 &&
              fabs(out_y[1]) <= 1e-6 && fabs(out_z[1] - b) <= 1e-6,
          "north pole maps to the semi-minor axis");
  require(status[2] == CUGEO_PROJ_ROW_NULL_INPUT && isnan(out_x[2]) &&
              causes[2] == CUGEO_PROJ_ROW_FAILURE_NONE,
          "null row");
  require(status[3] == CUGEO_PROJ_ROW_INVALID_INPUT && isnan(out_z[3]) &&
              causes[3] == CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT,
          "non-finite height");
  require(output_bits == 0x0b, "output validity");

  cugeo_proj_status_buffer shared_causes = io.status;
  io.failure_causes = &shared_causes;
  require(cugeo_proj_host_transform_3d(transform, &io, 0, 0, NULL,  &error) ==
              CUGEO_PROJ_BUFFER_ERROR,
          "failure causes that overlap status are rejected");

  io.failure_causes = NULL;
  io.out_y = io.x;
  require(cugeo_proj_host_transform_3d(transform, &io, 0, 0, NULL,  &error) ==
              CUGEO_PROJ_BUFFER_ERROR,
          "partial overlap is rejected");

  cugeo_proj_host_transform_release(transform);
  cugeo_proj_resolution_release(resolution);
  return 0;
}
