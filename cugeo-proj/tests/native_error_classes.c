// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public C ABI error classes and optional two-dimensional row causes on the
// host. The runtime PROJ decides which CRS definitions are invalid.
#include <cugeo/proj/resolution.h>

#include <proj.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#define ROWS 6
#define CAUSE_STRIDE 3
#define GUARD 0xA5u

static void require(int condition, const char *what) {
  if (!condition) {
    fprintf(stderr, "native error-class test failed: %s\n", what);
    exit(1);
  }
}

static cugeo_proj_error new_error(void) {
  cugeo_proj_error error;
  memset(&error, 0, sizeof(error));
  error.abi_size = sizeof(error);
  return error;
}

static void require_code(cugeo_proj_error_code expected, cugeo_proj_error_code actual,
                         const cugeo_proj_error *error, const char *what) {
  if (actual != expected) {
    fprintf(stderr, "%s: expected code %u, got %u: %s\n", what, (unsigned)expected,
            (unsigned)actual, error->message);
    exit(1);
  }
}

/* The oracle: whether the runtime PROJ's proj_create_crs_to_crs pairs
 * `definition` with EPSG:4326 in both directions. */
static int proj_pairs_crs(const char *definition) {
  PJ_CONTEXT *context = proj_context_create();
  require(context != NULL, "PROJ context");
  proj_log_level(context, PJ_LOG_NONE);
  PJ *forward = proj_create_crs_to_crs(context, definition, "EPSG:4326", NULL);
  PJ *inverse = proj_create_crs_to_crs(context, "EPSG:4326", definition, NULL);
  const int pairs = forward != NULL && inverse != NULL;
  proj_destroy(forward);
  proj_destroy(inverse);
  proj_context_destroy(context);
  return pairs;
}

/* Whether the runtime PROJ's proj_create reads `definition` as a CRS. */
static int proj_creates_crs(const char *definition) {
  PJ_CONTEXT *context = proj_context_create();
  require(context != NULL, "PROJ context");
  proj_log_level(context, PJ_LOG_NONE);
  PJ *object = proj_create(context, definition);
  const int crs = object != NULL && proj_is_crs(object);
  proj_destroy(object);
  proj_context_destroy(context);
  return crs;
}

static cugeo_proj_error_code plan_from_crs(const char *source, const char *target,
                                           cugeo_proj_error *error) {
  cugeo_proj_crs_plan_options options = {sizeof(options), source, target, 2, 1, 0, 0, 0};
  cugeo_proj_plan *plan = (cugeo_proj_plan *)(uintptr_t)1;
  const cugeo_proj_error_code code = cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, error);
  if (code == CUGEO_PROJ_SUCCESS) cugeo_proj_plan_release(plan);
  else require(plan == NULL, "a failed plan constructor clears its output");
  return code;
}

static cugeo_proj_error_code resolve(const char *request, cugeo_proj_error *error) {
  cugeo_proj_resolution *resolution = NULL;
  const cugeo_proj_error_code code = cugeo_proj_resolution_create(request, 0, 0, NULL,  &resolution, error);
  if (code == CUGEO_PROJ_SUCCESS) cugeo_proj_resolution_release(resolution);
  else require(resolution == NULL, "a failed resolution clears its output");
  return code;
}

static void celestial_body_policy(void) {
  static const struct {
    const char *source;
    const char *target;
    const char *source_body;
    const char *target_body;
    cugeo_proj_error_code expected;
  } cases[] = {
      {"EPSG:2047", "ESRI:104975", "Earth", "Sun", CUGEO_PROJ_UNSUPPORTED},
      {"ESRI:104975", "EPSG:2047", "Sun", "Earth", CUGEO_PROJ_UNSUPPORTED},
      {"EPSG:4326", "ESRI:104903", "Earth", "Moon", CUGEO_PROJ_UNSUPPORTED},
      {"EPSG:4326", "EPSG:32631", "Earth", "Earth", CUGEO_PROJ_SUCCESS},
      {"ESRI:104903", "ESRI:104903", "Moon", "Moon", CUGEO_PROJ_SUCCESS},
  };
  PJ_CONTEXT *context = proj_context_create();
  require(context != NULL, "PROJ context");
  proj_log_level(context, PJ_LOG_NONE);
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    PJ *source = proj_create(context, cases[i].source);
    PJ *target = proj_create(context, cases[i].target);
    require(source != NULL && target != NULL, "valid celestial CRS definitions");
    const char *source_body = proj_get_celestial_body_name(context, source);
    const char *target_body = proj_get_celestial_body_name(context, target);
    require(source_body != NULL && strcmp(source_body, cases[i].source_body) == 0,
            "source celestial body metadata");
    require(target_body != NULL && strcmp(target_body, cases[i].target_body) == 0,
            "target celestial body metadata");
    PJ_OPERATION_FACTORY_CONTEXT *factory = proj_create_operation_factory_context(context, NULL);
    require(factory != NULL, "PROJ operation factory");
    PJ_OBJ_LIST *operations = proj_create_operations(context, source, target, factory);
    if (operations != NULL) {
      require(proj_list_get_count(operations) > 0, "PROJ enumerates an operation");
      if (cases[i].expected == CUGEO_PROJ_UNSUPPORTED) {
        PJ *operation = proj_list_get(context, operations, 0);
        require(operation != NULL && proj_coordoperation_has_ballpark_transformation(context, operation),
                "the overridden celestial operation retains ballpark semantics");
        proj_destroy(operation);
      }
    } else {
      require(cases[i].expected == CUGEO_PROJ_UNSUPPORTED && proj_context_errno(context) != 0,
              "PROJ refuses operations between different named bodies");
    }
    char request[256];
    snprintf(request, sizeof(request), "{\"source\":\"%s\",\"target\":\"%s\"}",
             cases[i].source, cases[i].target);
    cugeo_proj_error error = new_error();
    require_code(cases[i].expected, resolve(request, &error), &error, request);
    proj_list_destroy(operations);
    proj_operation_factory_context_destroy(factory);
    proj_destroy(source);
    proj_destroy(target);
  }
  const char *policy = getenv("PROJ_IGNORE_CELESTIAL_BODY");
  if (policy == NULL || strcasecmp(policy, "NO") == 0 || strcasecmp(policy, "FALSE") == 0 ||
      strcasecmp(policy, "OFF") == 0) {
    const char *request = "{\"source\":\"+proj=longlat +R=1000000 +type=crs\","
                          "\"target\":\"EPSG:4326\"}";
    cugeo_proj_error error = new_error();
    require_code(CUGEO_PROJ_PROJ_ERROR, resolve(request, &error), &error,
                 "out-of-scope unnamed-body radius-policy refusal retains PROJ_ERROR");
  }
  proj_context_destroy(context);
}

static void authalic_radius_operations(void) {
  static const int pairs[][2] = {{3973, 6078}, {3973, 7357}, {3975, 4428}, {3975, 7358}};
  for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
    char source[32], target[32], request[256];
    snprintf(source, sizeof(source), "EPSG:%d", pairs[i][0]);
    snprintf(target, sizeof(target), "EPSG:%d", pairs[i][1]);
    PJ_CONTEXT *context = proj_context_create();
    require(context != NULL, "PROJ context");
    PJ *operation = proj_create_crs_to_crs(context, source, target, NULL);
    require(operation != NULL, "PROJ accepts the authalic-radius operation");
    const char *pipeline = proj_as_proj_string(context, operation, PJ_PROJ_5, NULL);
    require(pipeline != NULL && strstr(pipeline, "+R_A") != NULL,
            "the reference operation requires the authalic-radius flag");
    snprintf(request, sizeof(request), "{\"source\":\"%s\",\"target\":\"%s\"}", source, target);
    cugeo_proj_resolution *resolution = NULL;
    cugeo_proj_error error = new_error();
    require_code(CUGEO_PROJ_SUCCESS, cugeo_proj_resolution_create(request, 0, 0, NULL, &resolution, &error),
                 &error, request);
    uint32_t executor = 0;
    require_code(CUGEO_PROJ_UNSUPPORTED,
                 cugeo_proj_resolution_executor(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                                0, 0, NULL, &executor, &error), &error, request);
    cugeo_proj_resolution_release(resolution);
    proj_destroy(operation);
    proj_context_destroy(context);
  }
}

static void invalid_crs_definitions(void) {
  static const char *const definitions[] = {"EPSG:999999", "not a CRS", "EPSG:abc",
                                            "urn:ogc:def:coordinateOperation:EPSG::1173"};
  for (size_t index = 0; index < sizeof(definitions) / sizeof(definitions[0]); ++index) {
    const char *definition = definitions[index];
    require(!proj_pairs_crs(definition), "the runtime PROJ rejects the CRS definition");
    cugeo_proj_error error = new_error();
    require_code(CUGEO_PROJ_INVALID_CRS, plan_from_crs(definition, "EPSG:32631", &error),
                 &error, definition);
    error = new_error();
    require_code(CUGEO_PROJ_INVALID_CRS, plan_from_crs("EPSG:4326", definition, &error),
                 &error, definition);
    char request[128];
    snprintf(request, sizeof(request), "{\"source\": \"%s\", \"target\": \"EPSG:4326\"}",
             definition);
    error = new_error();
    require_code(CUGEO_PROJ_INVALID_CRS, resolve(request, &error), &error, request);
  }

  require(!proj_pairs_crs("EPSG:999999"), "the runtime PROJ rejects EPSG:999999");
  cugeo_proj_plan_options options = {sizeof(options), 999999, 32631, 2, 1, 0, 0, 0};
  cugeo_proj_plan *plan = NULL;
  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_INVALID_CRS, cugeo_proj_plan_create(&options, 0, 0, NULL,  &plan, &error), &error,
               "EPSG integer constructor");
  require(plan == NULL, "invalid EPSG plan output");
}

/* Whether the runtime PROJ's proj_create reads `definition` as coordinate
 * metadata: a CRS with a coordinate epoch. */
static int proj_creates_coordinate_metadata(const char *definition) {
  PJ_CONTEXT *context = proj_context_create();
  require(context != NULL, "PROJ context");
  proj_log_level(context, PJ_LOG_NONE);
  PJ *object = proj_create(context, definition);
  const int metadata = object != NULL && proj_get_type(object) == PJ_TYPE_COORDINATE_METADATA;
  proj_destroy(object);
  proj_context_destroy(context);
  return metadata;
}

/* Definitions the runtime PROJ pairs are never INVALID_CRS: compound,
 * coordinate-epoch and URN spellings and an untyped PROJ string, which
 * proj_create_crs_to_crs reads as a CRS and proj_create does not. Operation
 * resolution reads each as proj_create_crs_to_crs does. */
static void definitions_proj_accepts(void) {
  static const char *const definitions[] = {
      "EPSG:4326+5773",   "EPSG:32631+5773", "EPSG:9989@2020.0",
      "EPSG:7912@2020.0", "ITRF2014@2025.0", "urn:ogc:def:crs,crs:EPSG::4326,crs:EPSG::5773",
      "+proj=longlat +datum=WGS84"};
  for (size_t index = 0; index < sizeof(definitions) / sizeof(definitions[0]); ++index) {
    const char *definition = definitions[index];
    require(proj_pairs_crs(definition), "the runtime PROJ pairs the CRS definition");
    cugeo_proj_error error = new_error();
    cugeo_proj_error_code code = plan_from_crs(definition, "EPSG:32631", &error);
    if (code == CUGEO_PROJ_INVALID_CRS || code == CUGEO_PROJ_PROJ_ERROR)
      require_code(CUGEO_PROJ_UNSUPPORTED, code, &error, definition);
    error = new_error();
    code = plan_from_crs("EPSG:4326", definition, &error);
    if (code == CUGEO_PROJ_INVALID_CRS || code == CUGEO_PROJ_PROJ_ERROR)
      require_code(CUGEO_PROJ_UNSUPPORTED, code, &error, definition);

    char request[192];
    snprintf(request, sizeof(request), "{\"source\": \"%s\", \"target\": \"EPSG:4979\"}",
             definition);
    error = new_error();
    code = resolve(request, &error);
    if (code == CUGEO_PROJ_INVALID_CRS || code == CUGEO_PROJ_PROJ_ERROR)
      require_code(CUGEO_PROJ_UNSUPPORTED, code, &error, request);
  }

  /* The untyped PROJ string resolves and plans alike. */
  require(!proj_creates_crs("+proj=longlat +datum=WGS84"),
          "the runtime PROJ's proj_create does not read an untyped PROJ string as a CRS");
  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_SUCCESS,
               plan_from_crs("+proj=longlat +datum=WGS84", "EPSG:32631", &error), &error,
               "CRS plan from an untyped PROJ string");
  error = new_error();
  require_code(CUGEO_PROJ_SUCCESS,
               resolve("{\"source\": \"+proj=longlat +datum=WGS84\", \"target\": \"EPSG:32631\"}",
                       &error),
               &error, "resolution from an untyped PROJ string");

  /* Coordinate metadata supplies the batch epoch; a different requested epoch
   * contradicts it, and two different definition epochs ask for a point
   * motion. */
  require(proj_creates_coordinate_metadata("EPSG:9989@2020.0"),
          "the runtime PROJ reads EPSG:9989@2020.0 as coordinate metadata");
  error = new_error();
  require_code(CUGEO_PROJ_SUCCESS,
               resolve("{\"source\": \"EPSG:9989@2020.0\", \"target\": \"EPSG:7912\"}", &error),
               &error, "resolution from coordinate metadata");
  error = new_error();
  require_code(CUGEO_PROJ_INVALID_ARGUMENT,
               resolve("{\"source\": \"EPSG:9989@2020.0\", \"target\": \"EPSG:7912\", "
                       "\"epoch\": {\"choice\": \"supplied\", \"decimal_year\": \"2021\"}}",
                       &error),
               &error, "a requested epoch that differs from the definition's");
  error = new_error();
  require_code(CUGEO_PROJ_UNSUPPORTED,
               resolve("{\"source\": \"EPSG:9989@2020.0\", \"target\": \"EPSG:7912@2010.0\"}",
                       &error),
               &error, "two different definition epochs");
}

/* With PROJ_DATA naming a directory without proj.db, the runtime PROJ has no
 * database, and planning a valid pair is a PROJ fault, not an invalid CRS. */
static void database_unavailable(void) {
  PJ_CONTEXT *context = proj_context_create();
  require(context != NULL, "PROJ context");
  proj_log_level(context, PJ_LOG_NONE);
  require(proj_context_get_database_path(context) == NULL,
          "the runtime PROJ finds no database under PROJ_DATA");
  proj_context_destroy(context);

  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_PROJ_ERROR, plan_from_crs("EPSG:4326", "EPSG:32631", &error), &error,
               "CRS plan without a PROJ database");
  cugeo_proj_plan_options options = {sizeof(options), 4326, 32631, 2, 1, 0, 0, 0};
  cugeo_proj_plan *plan = NULL;
  error = new_error();
  require_code(CUGEO_PROJ_PROJ_ERROR, cugeo_proj_plan_create(&options, 0, 0, NULL,  &plan, &error), &error,
               "EPSG plan without a PROJ database");
  require(plan == NULL, "plan output without a PROJ database");
  error = new_error();
  require_code(CUGEO_PROJ_PROJ_ERROR,
               resolve("{\"source\": \"EPSG:4326\", \"target\": \"EPSG:32631\"}", &error),
               &error, "resolution without a PROJ database");
}

static void unimplemented_computation(void) {
  require(proj_pairs_crs("EPSG:4326") && proj_pairs_crs("EPSG:4978"),
          "the runtime PROJ resolves both CRSs");
  cugeo_proj_plan_options options = {sizeof(options), 4326, 4978, 2, 1, 0, 0, 0};
  cugeo_proj_plan *plan = NULL;
  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_UNSUPPORTED, cugeo_proj_plan_create(&options, 0, 0, NULL,  &plan, &error), &error,
               "a geographic to geocentric projection plan");
  require(plan == NULL, "unsupported plan output");
}

static void unavailable_grid(void) {
  static const char request[] = "{\"source\": \"EPSG:4326+5773\", \"target\": \"EPSG:4979\"}";
  require(proj_pairs_crs("EPSG:4326+5773") && proj_pairs_crs("EPSG:4979"),
          "the runtime PROJ resolves both CRSs");
  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_MISSING_RESOURCE, resolve(request, &error), &error,
               "no resource directory");
  require(strstr(error.message, "us_nga_egm96_15.tif") != NULL,
          "the rejection names the absent grid");

  const char *tmpdir = getenv("TMPDIR");
  char directory[192];
  const int length = snprintf(directory, sizeof(directory), "%s/cugeo-proj-empty-resources.XXXXXX",
                              tmpdir != NULL && tmpdir[0] != '\0' ? tmpdir : "/tmp");
  require(length > 0 && (size_t)length < sizeof(directory), "temporary directory path fits");
  require(mkdtemp(directory) != NULL, "temporary resource directory");
  char with_directory[sizeof(directory) + 128];
  const int request_length =
      snprintf(with_directory, sizeof(with_directory),
               "{\"source\": \"EPSG:4326+5773\", \"target\": \"EPSG:4979\", "
               "\"resource_directory\": \"%s\"}",
               directory);
  require(request_length > 0 && (size_t)request_length < sizeof(with_directory),
          "resource request fits");
  error = new_error();
  const cugeo_proj_error_code code = resolve(with_directory, &error);
  rmdir(directory);
  require_code(CUGEO_PROJ_MISSING_RESOURCE, code, &error, "empty resource directory");
  require(strstr(error.message, "us_nga_egm96_15.tif") != NULL,
          "the rejection names the absent grid");
}

typedef struct host_rows {
  double x[ROWS], y[ROWS], out_x[ROWS], out_y[ROWS];
  uint8_t validity;
  uint8_t out_validity[8];
  uint8_t status[ROWS];
  uint8_t causes[ROWS * CAUSE_STRIDE];
  cugeo_proj_bitmap input_bitmap, output_bitmap;
  cugeo_proj_status_buffer cause_buffer;
  cugeo_proj_transform_io io;
} host_rows;

static cugeo_proj_buffer buffer(double *values) {
  cugeo_proj_buffer value = {sizeof(cugeo_proj_buffer), 0, values, ROWS * sizeof(double), 0,
                             sizeof(double), ROWS};
  return value;
}

static void prepare(host_rows *rows, const double *x, const double *y, uint8_t validity,
                    int with_causes) {
  memset(rows, 0, sizeof(*rows));
  memcpy(rows->x, x, sizeof(rows->x));
  memcpy(rows->y, y, sizeof(rows->y));
  for (size_t row = 0; row < ROWS; ++row) rows->out_x[row] = rows->out_y[row] = -1.0;
  memset(rows->status, 0xEE, sizeof(rows->status));
  memset(rows->causes, GUARD, sizeof(rows->causes));
  rows->validity = validity;
  rows->input_bitmap = (cugeo_proj_bitmap){sizeof(cugeo_proj_bitmap), 0, &rows->validity, 1, 0,
                                           ROWS};
  rows->output_bitmap = (cugeo_proj_bitmap){sizeof(cugeo_proj_bitmap), 0, rows->out_validity,
                                            sizeof(rows->out_validity), 0, ROWS};
  rows->cause_buffer = (cugeo_proj_status_buffer){sizeof(cugeo_proj_status_buffer), 0,
                                                  rows->causes, sizeof(rows->causes), 1,
                                                  CAUSE_STRIDE, ROWS};
  rows->io.abi_size = sizeof(rows->io);
  rows->io.x = buffer(rows->x);
  rows->io.y = buffer(rows->y);
  rows->io.out_x = buffer(rows->out_x);
  rows->io.out_y = buffer(rows->out_y);
  rows->io.input_validity = &rows->input_bitmap;
  rows->io.output_validity = &rows->output_bitmap;
  rows->io.status = (cugeo_proj_status_buffer){sizeof(cugeo_proj_status_buffer), 0, rows->status,
                                               sizeof(rows->status), 0, 1, ROWS};
  rows->io.failure_causes = with_causes ? &rows->cause_buffer : NULL;
}

static uint8_t expected_cause(uint8_t status) {
  switch (status) {
    case CUGEO_PROJ_ROW_OK:
    case CUGEO_PROJ_ROW_NULL_INPUT:
      return CUGEO_PROJ_ROW_FAILURE_NONE;
    case CUGEO_PROJ_ROW_INVALID_INPUT:
      return CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT;
    case CUGEO_PROJ_ROW_OUT_OF_DOMAIN:
      return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
    case CUGEO_PROJ_ROW_NUMERICAL_FAILURE:
      return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
    default:
      require(0, "unknown row status");
      return 0;
  }
}

static cugeo_proj_plan *epsg_plan(uint32_t source, uint32_t target) {
  cugeo_proj_plan_options options = {sizeof(options), source, target, 2, 1, 0, 0, 0};
  cugeo_proj_plan *plan = NULL;
  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_SUCCESS, cugeo_proj_plan_create(&options, 0, 0, NULL,  &plan, &error), &error,
               "plan create");
  return plan;
}

/* Rows: valid, null, non-finite, outside the operation domain, valid, valid.
 * `expected_status` is the established row status of each row; row
 * `limits_row`, if below ROWS, lies outside an implementation limit instead. */
static void host_causes(uint32_t source, uint32_t target, const double *x, const double *y,
                        const uint8_t *expected_status, size_t limits_row) {
  cugeo_proj_plan *plan = epsg_plan(source, target);
  const uint8_t validity = 0x3D; /* row 1 is null */
  host_rows without, with;
  prepare(&without, x, y, validity, 0);
  prepare(&with, x, y, validity, 1);
  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_SUCCESS, cugeo_proj_transform_host(plan, &without.io, 0, 0, NULL,  &error), &error,
               "host transform without causes");
  require_code(CUGEO_PROJ_SUCCESS, cugeo_proj_transform_host(plan, &with.io, 0, 0, NULL,  &error), &error,
               "host transform with causes");
  require(memcmp(without.status, with.status, ROWS) == 0 &&
              memcmp(without.out_x, with.out_x, sizeof(with.out_x)) == 0 &&
              memcmp(without.out_y, with.out_y, sizeof(with.out_y)) == 0 &&
              memcmp(without.out_validity, with.out_validity, sizeof(with.out_validity)) == 0,
          "requesting causes leaves statuses, coordinates and validity unchanged");
  for (size_t row = 0; row < ROWS; ++row) {
    require(with.status[row] == expected_status[row], "established row status");
    require(with.causes[row * CAUSE_STRIDE + 1] ==
                (row == limits_row ? CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS
                                   : expected_cause(with.status[row])),
            "the cause of each row matches the check that failed it");
    require(with.causes[row * CAUSE_STRIDE] == GUARD &&
                with.causes[row * CAUSE_STRIDE + 2] == GUARD,
            "bytes between strided causes are untouched");
  }
  cugeo_proj_plan_release(plan);
}

static void rejected_cause_buffer(cugeo_proj_plan *plan, host_rows *rows,
                                  cugeo_proj_error_code expected, const char *what) {
  host_rows before = *rows;
  cugeo_proj_error error = new_error();
  require_code(expected, cugeo_proj_transform_host(plan, &rows->io, 0, 0, NULL,  &error), &error, what);
  require(memcmp(before.out_x, rows->out_x, sizeof(rows->out_x)) == 0 &&
              memcmp(before.out_y, rows->out_y, sizeof(rows->out_y)) == 0 &&
              memcmp(before.status, rows->status, sizeof(rows->status)) == 0 &&
              memcmp(before.causes, rows->causes, sizeof(rows->causes)) == 0 &&
              memcmp(before.out_validity, rows->out_validity, sizeof(rows->out_validity)) == 0,
          "a rejected descriptor leaves every output unchanged");
}

static void invalid_cause_descriptors(void) {
  static const double x[ROWS] = {3, 3, 3, 3, 3, 3};
  static const double y[ROWS] = {50, 50, 50, 50, 50, 50};
  cugeo_proj_plan *plan = epsg_plan(4326, 32631);
  host_rows rows;

  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.abi_size -= 1;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_INVALID_ARGUMENT, "cause abi_size");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.reserved = 1;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_INVALID_ARGUMENT, "cause reserved field");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.count = ROWS - 1;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_INVALID_ARGUMENT, "cause count");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.extent_bytes = (ROWS - 1) * CAUSE_STRIDE + 1;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "cause extent");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.stride_bytes = 0;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "cause stride");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.data = NULL;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "null cause data");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.data = rows.status;
  rows.cause_buffer.extent_bytes = sizeof(rows.status);
  rows.cause_buffer.offset_bytes = 0;
  rows.cause_buffer.stride_bytes = 1;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "causes alias status");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.data = (uint8_t *)rows.x;
  rows.cause_buffer.extent_bytes = sizeof(rows.x);
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "causes alias input x");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.data = (uint8_t *)rows.out_y;
  rows.cause_buffer.extent_bytes = sizeof(rows.out_y);
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "causes alias output y");
  prepare(&rows, x, y, 0x3F, 1);
  rows.cause_buffer.data = rows.out_validity;
  rows.cause_buffer.extent_bytes = sizeof(rows.out_validity);
  rows.cause_buffer.offset_bytes = 0;
  rows.cause_buffer.stride_bytes = 1;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "causes alias output validity");
  prepare(&rows, x, y, 0x3F, 1);
  rows.input_bitmap.data = rows.causes + 1;
  rows.input_bitmap.extent_bytes = 1;
  rejected_cause_buffer(plan, &rows, CUGEO_PROJ_BUFFER_ERROR, "causes alias input validity");

  host_rows empty;
  prepare(&empty, x, y, 0x3F, 1);
  empty.io.x.count = empty.io.y.count = empty.io.out_x.count = empty.io.out_y.count = 0;
  empty.io.status.count = empty.cause_buffer.count = 0;
  empty.input_bitmap.count = empty.output_bitmap.count = 0;
  empty.cause_buffer.data = NULL;
  empty.cause_buffer.extent_bytes = 0;
  empty.cause_buffer.offset_bytes = 0;
  cugeo_proj_error error = new_error();
  require_code(CUGEO_PROJ_SUCCESS, cugeo_proj_transform_host(plan, &empty.io, 0, 0, NULL,  &error), &error,
               "an empty call accepts an empty cause buffer");
  cugeo_proj_plan_release(plan);
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--without-proj-database") == 0) {
    database_unavailable();
    return 0;
  }
  require(argc == 1, "usage: native_error_classes [--without-proj-database]");
  celestial_body_policy();
  authalic_radius_operations();
  invalid_crs_definitions();
  definitions_proj_accepts();
  unimplemented_computation();
  unavailable_grid();

  const double nan = NAN;
  const double forward_x[ROWS] = {3.0, 3.0, nan, 3.0, 0.5, 5.5};
  const double forward_y[ROWS] = {50.0, 50.0, 50.0, 91.0, 0.0, 83.9};
  const uint8_t forward_status[ROWS] = {CUGEO_PROJ_ROW_OK,           CUGEO_PROJ_ROW_NULL_INPUT,
                                        CUGEO_PROJ_ROW_INVALID_INPUT, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
                                        CUGEO_PROJ_ROW_OK,           CUGEO_PROJ_ROW_OK};
  host_causes(4326, 32631, forward_x, forward_y, forward_status, ROWS);

  const double inverse_x[ROWS] = {500000.0, 500000.0, 500000.0, 1e300, 400000.0, 600000.0};
  const double inverse_y[ROWS] = {5500000.0, 5500000.0, INFINITY, 1.0e9, 0.0, 4000000.0};
  const uint8_t inverse_status[ROWS] = {CUGEO_PROJ_ROW_OK,           CUGEO_PROJ_ROW_NULL_INPUT,
                                        CUGEO_PROJ_ROW_INVALID_INPUT, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
                                        CUGEO_PROJ_ROW_OK,           CUGEO_PROJ_ROW_OK};
  host_causes(32631, 4326, inverse_x, inverse_y, inverse_status, ROWS);

  const double composed_x[ROWS] = {500000.0, 500000.0, nan, 1e300, 400000.0, 600000.0};
  const double composed_y[ROWS] = {5500000.0, 5500000.0, 0.0, 1.0e9, 0.0, 4000000.0};
  host_causes(32631, 3857, composed_x, composed_y, inverse_status, ROWS);

  /* Web Mercator: PROJ rejects latitude 90.1 and answers latitude 89.5, which
   * lies beyond the projection's implementation limit of 85.0511 degrees. */
  const double mercator_x[ROWS] = {3.0, 3.0, nan, 1.0, 0.5, 1.0};
  const double mercator_y[ROWS] = {50.0, 50.0, 50.0, 90.1, 0.0, 89.5};
  const uint8_t mercator_status[ROWS] = {CUGEO_PROJ_ROW_OK,           CUGEO_PROJ_ROW_NULL_INPUT,
                                         CUGEO_PROJ_ROW_INVALID_INPUT, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
                                         CUGEO_PROJ_ROW_OK,           CUGEO_PROJ_ROW_OUT_OF_DOMAIN};
  host_causes(4326, 3857, mercator_x, mercator_y, mercator_status, 5);

  invalid_cause_descriptors();
  return 0;
}
