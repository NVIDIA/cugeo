// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Merge-tier public CRS ownership and caller buffers against runtime PROJ. */
#include <cugeo/proj/crs.h>
#include <proj.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static cugeo_proj_error error = {sizeof(cugeo_proj_error), 0, {0}};

static cugeo_proj_crs *create(const char *definition) {
  char request[1024];
  snprintf(request, sizeof(request), "{\"format\":\"definition\",\"value\":\"%s\"}", definition);
  cugeo_proj_crs *crs = NULL;
  assert(cugeo_proj_crs_create(request, 0, 0, NULL, &crs, &error) == CUGEO_PROJ_SUCCESS);
  assert(crs);
  memset(request, 0, sizeof(request));
  return crs;
}

static void preparation_admission(void) {
  const char *request = "{\"format\":\"authority\",\"authority\":\"EPSG\",\"code\":\"4326\"}";
  cugeo_proj_preparation_info facts = {.abi_size = sizeof(facts)};
  cugeo_proj_crs *crs = (cugeo_proj_crs *)1;
  assert(cugeo_proj_crs_create(request, 1, 0, &facts, &crs, &error) == CUGEO_PROJ_RESOURCE_LIMIT);
  assert(crs == NULL && facts.admitted == 0 && facts.retained_bytes == SIZE_MAX);
  assert(facts.peak_bytes > 1);
  assert(cugeo_proj_crs_create(request, 100000, 100000, &facts, &crs, &error) == CUGEO_PROJ_RESOURCE_LIMIT);
  assert(crs == NULL && facts.admitted == 0);
  assert(cugeo_proj_crs_create(request, 100000, 37, &facts, &crs, &error) == CUGEO_PROJ_SUCCESS);
  assert(crs && facts.admitted == 1 && facts.retained_bytes > 37);
  assert(facts.peak_bytes >= facts.retained_bytes && facts.peak_bytes <= 100000);
  char output[8] = "canary";
  size_t required = 99;
  assert(cugeo_proj_crs_info(crs, 1, 0, &facts, output, sizeof(output), &required, &error) == CUGEO_PROJ_RESOURCE_LIMIT);
  assert(required == 0 && facts.admitted == 0 && facts.retained_bytes == SIZE_MAX);
  assert(strcmp(output, "canary") == 0);
  assert(cugeo_proj_crs_info(crs, 100000, 37, &facts, NULL, 0, &required, &error) == CUGEO_PROJ_SUCCESS);
  assert(required > sizeof(output) && facts.admitted == 1 && facts.retained_bytes == 37);
  assert(facts.metadata_axis_count == 2);
  assert(cugeo_proj_crs_info(crs, 100000, 37, &facts, output, sizeof(output), &required, &error) == CUGEO_PROJ_BUFFER_ERROR);
  assert(strcmp(output, "canary") == 0);
  for (unsigned query = 0; query != 2; ++query) {
    uint32_t result = 99;
    uint32_t status = query == 0
        ? cugeo_proj_crs_family(crs, 1, 0, &facts, &result, &error)
        : cugeo_proj_crs_equivalent_epsg(crs, 0, 1, 0, &facts, &result, &error);
    assert(status == CUGEO_PROJ_RESOURCE_LIMIT && result == 0);
    assert(facts.admitted == 0 && facts.retained_bytes == SIZE_MAX);
    assert(facts.peak_bytes > 1);
    status = query == 0
        ? cugeo_proj_crs_family(crs, 100000, 37, &facts, &result, &error)
        : cugeo_proj_crs_equivalent_epsg(crs, 0, 100000, 37, &facts, &result, &error);
    assert(status == CUGEO_PROJ_SUCCESS);
    assert(result == (query == 0 ? CUGEO_PROJ_FAMILY_WGS84_GEOGRAPHIC : 4326));
    assert(facts.admitted == 1 && facts.retained_bytes == 37);
    assert(facts.peak_bytes > 37 && facts.peak_bytes <= 100000);
    size_t short_capacity = facts.peak_bytes - 1;
    result = 99;
    status = query == 0
        ? cugeo_proj_crs_family(crs, short_capacity, 37, &facts, &result, &error)
        : cugeo_proj_crs_equivalent_epsg(crs, 0, short_capacity, 37, &facts, &result, &error);
    assert(status == CUGEO_PROJ_RESOURCE_LIMIT && result == 0);
    status = query == 0
        ? cugeo_proj_crs_family(crs, 100000, 100000, &facts, &result, &error)
        : cugeo_proj_crs_equivalent_epsg(crs, 0, 100000, 100000, &facts, &result, &error);
    assert(status == CUGEO_PROJ_RESOURCE_LIMIT && result == 0);
  }
  cugeo_proj_crs_release(crs);
}

static char *wkt(cugeo_proj_crs *crs) {
  size_t required = 0;
  assert(cugeo_proj_crs_export(crs, CUGEO_PROJ_CRS_WKT2_2019, NULL, 0, &required, &error) == 0);
  assert(required > 1);
  char short_buffer[] = "guard";
  assert(cugeo_proj_crs_export(crs, CUGEO_PROJ_CRS_WKT2_2019, short_buffer, sizeof(short_buffer), &required, &error) == CUGEO_PROJ_BUFFER_ERROR);
  assert(strcmp(short_buffer, "guard") == 0);
  char *buffer = malloc(required);
  assert(buffer);
  assert(cugeo_proj_crs_export(crs, CUGEO_PROJ_CRS_WKT2_2019, buffer, required, &required, &error) == 0);
  assert(strlen(buffer) + 1 == required);
  return buffer;
}

static char *reference_form(PJ_CONTEXT *ctx, const char *definition, unsigned form) {
  PJ *crs = proj_create(ctx, definition);
  assert(crs && proj_is_crs(crs));
  const char *options[] = {"MULTILINE=NO", NULL};
  const char *text = form == 4 ? proj_as_projjson(ctx, crs, NULL)
      : proj_as_wkt(ctx, crs, form < 2 ? PJ_WKT2_2019 : PJ_WKT1_GDAL, options);
  assert(text && *text);
  char *copy = malloc(strlen(text) + 1);
  assert(copy);
  strcpy(copy, text);
  if (form == 1 || form == 3) {
    const char *token = form == 1 ? ",ID[" : ",AUTHORITY[";
    char *node;
    while ((node = strstr(copy, token)) != NULL) {
      char *end = strchr(node, '[') + 1;
      unsigned depth = 1;
      int quoted = 0;
      while (*end && depth) {
        if (*end == '"') quoted = !quoted;
        if (!quoted && *end == '[') ++depth;
        if (!quoted && *end == ']') --depth;
        ++end;
      }
      assert(depth == 0);
      memmove(node, end, strlen(end) + 1);
    }
  }
  PJ *roundtrip = proj_create(ctx, copy);
  assert(roundtrip && proj_is_equivalent_to_with_ctx(ctx, crs, roundtrip,
      PJ_COMP_EQUIVALENT_EXCEPT_AXIS_ORDER_GEOGCRS));
  proj_destroy(roundtrip);
  proj_destroy(crs);
  return copy;
}

static cugeo_proj_buffer coordinate(double *value) {
  cugeo_proj_buffer buffer = {sizeof(buffer), 0, value, sizeof(*value), 0, sizeof(*value), 1};
  return buffer;
}

static size_t projection_reference(PJ_CONTEXT *ctx, const char *source,
                                   const char *target, double longitude, double latitude,
                                   unsigned form) {
  char *source_wkt = reference_form(ctx, source, form);
  char *target_wkt = reference_form(ctx, target, form);
  PJ *raw = proj_create_crs_to_crs(ctx, source, target, NULL);
  assert(raw);
  PJ *forward = proj_normalize_for_visualization(ctx, raw);
  proj_destroy(raw);
  assert(forward);
  size_t compared = 0;
  for (int inverse = 0; inverse != 2; ++inverse) {
    cugeo_proj_crs_plan_options options = {
      sizeof(options), inverse ? target_wkt : source_wkt,
      inverse ? source_wkt : target_wkt, 2, 1, 0, 0, 0
    };
    cugeo_proj_plan *plan = NULL;
    uint32_t code = cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, &error);
    if (code != CUGEO_PROJ_SUCCESS) {
      fprintf(stderr, "WKT plan %s -> %s inverse=%d: %u %s\n", source, target, inverse, code, error.message);
    }
    assert(code == CUGEO_PROJ_SUCCESS && plan);
    PJ *projected = proj_create(ctx, target);
    assert(projected);
    PJ *cs = proj_crs_get_coordinate_system(ctx, projected);
    assert(cs);
    double factor = 0;
    assert(proj_cs_get_axis_info(ctx, cs, 0, NULL, NULL, NULL, &factor, NULL, NULL, NULL));
    assert(factor > 0);
    proj_destroy(cs);
    proj_destroy(projected);
    for (int point = 0; point != 3; ++point) {
      PJ_COORD geographic = proj_coord(longitude + point * 0.05, latitude + point * 0.05, 0, 0);
      PJ_COORD input = inverse ? proj_trans(forward, PJ_FWD, geographic) : geographic;
      PJ_COORD expected = proj_trans(forward, inverse ? PJ_INV : PJ_FWD, input);
      assert(isfinite(expected.xy.x) && isfinite(expected.xy.y));
      double x = input.xy.x, y = input.xy.y, out_x = NAN, out_y = NAN;
      uint8_t status = 99;
      cugeo_proj_transform_io io = {
        sizeof(io), 0, coordinate(&x), coordinate(&y), coordinate(&out_x), coordinate(&out_y),
        NULL, NULL, {sizeof(cugeo_proj_status_buffer), 0, &status, 1, 0, 1, 1}, NULL
      };
      assert(cugeo_proj_transform_host(plan, &io, 0, 0, NULL,  &error) == CUGEO_PROJ_SUCCESS);
      assert(status == CUGEO_PROJ_ROW_OK);
      /* A degree discrepancy times this equatorial upper bound is in metres. */
      double unit = inverse ? 111320.0 : factor;
      double dx = (out_x - expected.xy.x) * unit;
      double dy = (out_y - expected.xy.y) * unit;
      assert(isfinite(dx) && isfinite(dy) && dx * dx + dy * dy <= 1e-12);
      ++compared;
    }
    cugeo_proj_plan_release(plan);
  }
  proj_destroy(forward);
  free(source_wkt);
  free(target_wkt);
  return compared;
}

static void full_definition_plans(PJ_CONTEXT *ctx) {
  size_t compared = 0;
  for (unsigned zone = 1; zone <= 60; ++zone) {
    for (unsigned south = 0; south != 2; ++south) {
      char target[32];
      snprintf(target, sizeof(target), "EPSG:%u", (south ? 32700 : 32600) + zone);
      for (unsigned form = 0; form < 5; ++form)
        compared += projection_reference(ctx, "EPSG:4326", target, zone * 6.0 - 183.0, south ? -30 : 30, form);
    }
  }
  const struct { const char *source, *target; double longitude, latitude; } cases[] = {
    {"EPSG:4326", "EPSG:3857", 3, 40},
    {"OGC:CRS84", "EPSG:3395", 3, 40},
    {"EPSG:4326", "EPSG:4087", 3, 40},
    {"EPSG:4326", "EPSG:7777", 93.25, 10.25},
    {"EPSG:4326", "EPSG:8035", -61, 11},
    {"EPSG:4326", "+proj=tmerc +lat_0=10.25 +lon_0=93.25 +k=0.9999428 +x_0=304800 +y_0=304800 +datum=WGS84 +units=ft +type=crs", 93.25, 10.25},
    {"EPSG:4326", "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 +x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs", -90, 35},
    {"EPSG:4326", "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs", 10, 35},
    {"EPSG:4289", "EPSG:28992", 5.4, 52},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
    for (unsigned form = 0; form < 5; ++form)
      compared += projection_reference(ctx, cases[i].source, cases[i].target, cases[i].longitude, cases[i].latitude, form);
  }
  assert(compared != 0);
  printf("native full-definition plans: %zu independent coordinate/status comparisons, PROJ %s\n", compared, proj_info().version);
}

static void identity_admission(PJ_CONTEXT *ctx) {
  char *geographic = reference_form(ctx, "EPSG:4326", 0);
  cugeo_proj_crs_plan_options options = {sizeof(options), geographic, "OGC:CRS84", 2, 1, 0, 0, 1};
  cugeo_proj_plan *plan = (cugeo_proj_plan *)1;
  assert(cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, &error) == CUGEO_PROJ_SUCCESS && plan == NULL);
  options.target_crs = "EPSG:32631";
  assert(cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, &error) == CUGEO_PROJ_SUCCESS && plan != NULL);
  cugeo_proj_plan_release(plan);
  options.allow_identity = 2;
  plan = (cugeo_proj_plan *)1;
  assert(cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, &error) == CUGEO_PROJ_UNSUPPORTED && plan == NULL);
  options.allow_identity = 1;
  const char *unsupported[] = {"EPSG:4979", "EPSG:4978", "EPSG:5703", "EPSG:4326+5703"};
  for (size_t i = 0; i < sizeof(unsupported)/sizeof(*unsupported); ++i) {
    options.source_crs = options.target_crs = unsupported[i];
    plan = (cugeo_proj_plan *)1;
    assert(cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, &error) == CUGEO_PROJ_UNSUPPORTED && plan == NULL);
  }
  options.source_crs = options.target_crs = "GEOGCRS[\"broken\"]";
  plan = (cugeo_proj_plan *)1;
  assert(cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, &error) == CUGEO_PROJ_INVALID_CRS && plan == NULL);
  free(geographic);
}

static void additional_meanings(PJ_CONTEXT *ctx) {
  const char *geographic = "+proj=longlat +datum=WGS84 +no_defs +type=crs";
  char *plain = reference_form(ctx, geographic, 1);
  size_t compared = 0;
  compared += projection_reference(ctx, "OGC:CRS84", "EPSG:32631", 3, 40, 0);
  compared += projection_reference(ctx, plain, "EPSG:32631", 3, 40, 0);
  compared += projection_reference(ctx, geographic, "EPSG:32631", 3, 40, 0);
  compared += projection_reference(ctx, "EPSG:4326",
      "+proj=utm +zone=31 +datum=WGS84 +units=m +no_defs +type=crs", 3, 40, 0);
  compared += projection_reference(ctx, "EPSG:4326",
      "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs +type=crs", 3, 40, 0);
  free(plain);
  const char *unavailable[] = {"EPSG:4269", "EPSG:4258", "EPSG:6318", "EPSG:2154",
      "+proj=longlat +a=6378000 +rf=298.3 +type=crs", "+proj=longlat +R=6371000 +type=crs"};
  for (size_t i = 0; i < sizeof(unavailable)/sizeof(*unavailable); ++i) {
    PJ *valid = proj_create(ctx, unavailable[i]);
    assert(valid && proj_is_crs(valid));
    const char *other = proj_get_type(valid) == PJ_TYPE_GEOGRAPHIC_2D_CRS ? "EPSG:32631" : "EPSG:4326";
    proj_destroy(valid);
    for (unsigned inverse = 0; inverse < 2; ++inverse) {
      cugeo_proj_crs_plan_options options = {sizeof(options),
          inverse ? other : unavailable[i], inverse ? unavailable[i] : other, 2, 1, 0, 0, 0};
      cugeo_proj_plan *plan = (cugeo_proj_plan *)1;
      assert(cugeo_proj_plan_create_crs(&options, 0, 0, NULL,  &plan, &error) == CUGEO_PROJ_UNSUPPORTED && plan == NULL);
    }
  }
  assert(compared != 0);
  printf("native additional meanings: %zu independent coordinate/status comparisons and typed refusals\n", compared);
}

int main(int argc, char **argv) {
  assert(cugeo_proj_abi_version() == CUGEO_PROJ_ABI_VERSION);
  PJ_CONTEXT *ctx = proj_context_create();
  assert(ctx);
  proj_context_set_enable_network(ctx, 0);
  if (argc == 2 && strcmp(argv[1], "--without-proj-database") == 0) {
    assert(proj_context_get_database_path(ctx) == NULL);
    cugeo_proj_crs *out = (cugeo_proj_crs *)1;
    assert(cugeo_proj_crs_create("{\"format\":\"authority\",\"authority\":\"EPSG\",\"code\":\"99999999\"}", 0, 0, NULL, &out, &error) == CUGEO_PROJ_PROJ_ERROR);
    assert(out == NULL);
    proj_context_destroy(ctx);
    return 0;
  }
  assert(proj_context_get_database_path(ctx));
  if (argc == 2 && strcmp(argv[1], "--catalog-forms") == 0) {
    full_definition_plans(ctx);
    additional_meanings(ctx);
    proj_context_destroy(ctx);
    return 0;
  }
  assert(argc == 1);
  preparation_admission();
  full_definition_plans(ctx);
  identity_admission(ctx);
  additional_meanings(ctx);
  const unsigned horizontal[] = {4326, 32631, 3857};
  for (size_t i = 0; i < sizeof(horizontal) / sizeof(*horizontal); ++i) {
    char authority[32];
    snprintf(authority, sizeof(authority), "EPSG:%u", horizontal[i]);
    PJ *reference = proj_create(ctx, authority);
    assert(reference);
    PJ_TYPE kind = proj_get_type(reference);
    assert(kind == PJ_TYPE_GEOGRAPHIC_2D_CRS || kind == PJ_TYPE_PROJECTED_CRS);
    assert(cugeo_proj_validate_horizontal_epsg(horizontal[i], &error) == CUGEO_PROJ_SUCCESS);
    proj_destroy(reference);
  }
  assert(cugeo_proj_validate_horizontal_epsg(4979, &error) == CUGEO_PROJ_UNSUPPORTED);
  assert(cugeo_proj_validate_horizontal_epsg(7405, &error) == CUGEO_PROJ_UNSUPPORTED);
  assert(cugeo_proj_validate_horizontal_epsg(99999999, &error) == CUGEO_PROJ_INVALID_CRS);
  const char *definitions[] = {"EPSG:4326", "EPSG:6318", "EPSG:32631", "EPSG:4978",
                               "EPSG:4979", "EPSG:5703", "EPSG:7405", "OGC:CRS84"};
  size_t compared = 0;
  for (size_t i = 0; i < sizeof(definitions) / sizeof(*definitions); ++i) {
    cugeo_proj_crs *crs = create(definitions[i]);
    PJ *reference = proj_create(ctx, definitions[i]);
    assert(reference);
    PJ *horizontal_crs = proj_get_type(reference) == PJ_TYPE_COMPOUND_CRS
        ? proj_crs_get_sub_crs(ctx, reference, 0) : proj_clone(ctx, reference);
    assert(horizontal_crs);
    PJ_TYPE horizontal_kind = proj_get_type(horizontal_crs);
    uint32_t geographic = 99;
    assert(cugeo_proj_crs_is_geographic(crs, &geographic, &error) == CUGEO_PROJ_SUCCESS);
    assert(geographic == (horizontal_kind == PJ_TYPE_GEOGRAPHIC_2D_CRS ||
                          horizontal_kind == PJ_TYPE_GEOGRAPHIC_3D_CRS));
    proj_destroy(horizontal_crs);
    char *definition = wkt(crs);
    cugeo_proj_crs_release(crs);
    PJ *actual = proj_create(ctx, definition);
    assert(actual && proj_is_equivalent_to_with_ctx(ctx, reference, actual, PJ_COMP_EQUIVALENT));
    free(definition);
    proj_destroy(actual);
    proj_destroy(reference);
    ++compared;
  }
  assert(compared != 0);
  cugeo_proj_crs *compound = create("EPSG:7405"), *child = NULL;
  assert(cugeo_proj_crs_component(compound, 0, 0, &child, &error) == 0 && child);
  cugeo_proj_crs_release(compound);
  char *definition = wkt(child);
  PJ *actual = proj_create(ctx, definition), *reference = proj_create(ctx, "EPSG:27700");
  assert(actual && reference && proj_is_equivalent_to_with_ctx(ctx, reference, actual, PJ_COMP_EQUIVALENT));
  free(definition);
  proj_destroy(actual);
  proj_destroy(reference);
  cugeo_proj_crs_release(child);
  cugeo_proj_crs *latlon = create("EPSG:4326"), *lonlat = create("OGC:CRS84");
  uint32_t geographic = 99;
  assert(cugeo_proj_crs_is_geographic(NULL, &geographic, &error) == CUGEO_PROJ_INVALID_ARGUMENT && geographic == 0);
  assert(cugeo_proj_crs_is_geographic(latlon, NULL, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
  uint32_t equal = 99;
  assert(cugeo_proj_crs_equals(latlon, lonlat, 0, &equal, &error) == 0 && equal == 0);
  assert(cugeo_proj_crs_equals(latlon, lonlat, 1, &equal, &error) == 0 && equal == 1);
  for (size_t i = 0; i < sizeof(definitions) / sizeof(*definitions); ++i) {
    cugeo_proj_crs *crs = create(definitions[i]);
    PJ *original = proj_create(ctx, definitions[i]);
    assert(original);
    for (uint32_t criterion = 0; criterion < 2; ++criterion) {
      uint32_t code = 99;
      assert(cugeo_proj_crs_equivalent_epsg(crs, criterion, 0, 0, NULL,  &code, &error) == 0);
      if (code != 0) {
        char identifier[32];
        snprintf(identifier, sizeof(identifier), "EPSG:%u", code);
        PJ *candidate = proj_create(ctx, identifier);
        assert(candidate && proj_is_equivalent_to_with_ctx(ctx, original, candidate,
            criterion == 0 ? PJ_COMP_EQUIVALENT : PJ_COMP_EQUIVALENT_EXCEPT_AXIS_ORDER_GEOGCRS));
        proj_destroy(candidate);
      }
    }
    proj_destroy(original);
    cugeo_proj_crs_release(crs);
  }
  uint32_t code = 99;
  const char *family_definitions[] = {
      "EPSG:4326", "OGC:CRS84", "EPSG:32631", "EPSG:32756", "EPSG:3857",
      "EPSG:3395", "EPSG:4087", "EPSG:3035", "EPSG:4269", "EPSG:4979"};
  const uint32_t families[] = {
      CUGEO_PROJ_FAMILY_WGS84_GEOGRAPHIC, CUGEO_PROJ_FAMILY_WGS84_GEOGRAPHIC,
      CUGEO_PROJ_FAMILY_WGS84_UTM, CUGEO_PROJ_FAMILY_WGS84_UTM,
      CUGEO_PROJ_FAMILY_WEB_MERCATOR, CUGEO_PROJ_FAMILY_WORLD_MERCATOR,
      CUGEO_PROJ_FAMILY_EQUIDISTANT_CYLINDRICAL, CUGEO_PROJ_FAMILY_UNLISTED,
      CUGEO_PROJ_FAMILY_UNLISTED, CUGEO_PROJ_FAMILY_UNLISTED};
  for (size_t i = 0; i < sizeof(families) / sizeof(*families); ++i) {
    cugeo_proj_crs *crs = create(family_definitions[i]);
    uint32_t profile = 99;
    assert(cugeo_proj_crs_family(crs, 0, 0, NULL,  &profile, &error) == 0);
    assert(profile == families[i]);
    cugeo_proj_crs_release(crs);
  }
  uint32_t profile = 99;
  assert(cugeo_proj_crs_family(NULL, 0, 0, NULL,  &profile, &error) == CUGEO_PROJ_INVALID_ARGUMENT && profile == 0);
  assert(cugeo_proj_crs_family(latlon, 0, 0, NULL,  NULL, &error) == CUGEO_PROJ_INVALID_ARGUMENT);
  assert(cugeo_proj_crs_equivalent_epsg(lonlat, 1, 0, 0, NULL,  &code, &error) == 0 && code == 4326);
  assert(cugeo_proj_crs_equivalent_epsg(NULL, 0, 0, 0, NULL,  &code, &error) == CUGEO_PROJ_INVALID_ARGUMENT && code == 0);
  equal = 99;
  assert(cugeo_proj_crs_equals(latlon, lonlat, 2, &equal, &error) == CUGEO_PROJ_INVALID_ARGUMENT && equal == 0);
  size_t required = 99;
  assert(cugeo_proj_crs_export(NULL, 2, NULL, 0, &required, &error) == CUGEO_PROJ_INVALID_ARGUMENT && required == 0);
  assert(cugeo_proj_crs_equals(NULL, latlon, 0, &equal, &error) == CUGEO_PROJ_INVALID_ARGUMENT && equal == 0);
  child = (cugeo_proj_crs *)1;
  assert(cugeo_proj_crs_create("{\"format\":\"definition\",\"value\":\"EPSG:99999999\"}", 0, 0, NULL, &child, &error) == CUGEO_PROJ_INVALID_CRS && child == NULL);
  error.abi_size = 0;
  child = (cugeo_proj_crs *)1;
  assert(cugeo_proj_crs_create("{}", 0, 0, NULL, &child, &error) == CUGEO_PROJ_INVALID_ARGUMENT && child == NULL);
  cugeo_proj_crs_release(latlon);
  cugeo_proj_crs_release(lonlat);
  cugeo_proj_crs_release(NULL);
  proj_context_destroy(ctx);
  printf("native CRS: %zu runtime reference definitions and ownership/buffer controls passed\n", compared);
  return 0;
}
