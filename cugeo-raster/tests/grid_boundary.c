/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */

/* Merge-tier public cugeo-proj boundary fixture. Real execution/certification
 * delegates to the selected library; only explicit provider failures are injected.
 * docs/suggested-output-contract.md owns retained selection, closed domains and
 * independent row checks. No reference-engine symbols are interposed. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "cugeo/proj/crs.h"
#include "cugeo/proj/resolution.h"

typedef struct domain {
  const cugeo_proj_host_transform *owner;
  double a, b, c, d;
} domain;

static domain domains[8192];
static double forward_points[8192][2];
static size_t forward_point_count;
static size_t domain_count, selections, inverses, wrong_inverse_source;
static size_t checked_points, checked_lines, uncovered_points, uncovered_lines;
static int injected, border_forward;
static pid_t participant;
static const cugeo_proj_host_transform *forward, *inverse;

static FILE *report(void) {
  FILE *file = fopen(getenv("CUGEO_GRID_GUARD_REPORT"), "a");
  if (!file) abort();
  return file;
}

static void *symbol(const char *name) {
  void *owner = dlopen(getenv("CUGEO_PROJ_LIBRARY"), RTLD_NOW | RTLD_LOCAL);
  void *address = owner ? dlsym(owner, name) : NULL;
  if (!address) abort();
  return address;
}

static int mode(const char *value) {
  const char *requested = getenv("CUGEO_GRID_GUARD_MODE");
  return requested && strcmp(requested, value) == 0;
}

static int covers(const domain *value, const domain *bounds) {
  return value->owner == bounds->owner && value->a <= bounds->a &&
         value->b <= bounds->b && value->c >= bounds->c && value->d >= bounds->d;
}

static int certified(const domain *bounds) {
  for (size_t i = 0; i < domain_count; ++i)
    if (covers(&domains[i], bounds)) return 1;
  return 0;
}

cugeo_proj_error_code cugeo_proj_resolution_create(
    const char *request,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,  cugeo_proj_resolution **out, cugeo_proj_error *error) {
  participant = getpid();
  ++selections;
  cugeo_proj_error_code (*real)(const char *, size_t, size_t, cugeo_proj_preparation_info *, cugeo_proj_resolution **,
                               cugeo_proj_error *) = symbol("cugeo_proj_resolution_create");
  return real(request, memory_budget_bytes, retained_input_bytes, memory_info, out, error);
}

uint32_t cugeo_proj_crs_family(const cugeo_proj_crs *crs, size_t memory_budget_bytes, size_t retained_input_bytes, cugeo_proj_preparation_info *memory_info,  uint32_t *family,
                             cugeo_proj_error *error) {
  participant = getpid();
  uint32_t (*real)(const cugeo_proj_crs *, size_t, size_t, cugeo_proj_preparation_info *, uint32_t *, cugeo_proj_error *) = symbol("cugeo_proj_crs_family");
  uint32_t code = real(crs, memory_budget_bytes, retained_input_bytes, memory_info, family, error);
  /* Real Web Mercator execution lets policy be checked independently of
   * unavailable World Mercator/equidistant-cylindrical executors. */
  if (!code && mode("family_policy") && *family == CUGEO_PROJ_FAMILY_WEB_MERCATOR) {
    *family = strcmp(getenv("CUGEO_GRID_FAMILY"), "world") == 0 ?
        CUGEO_PROJ_FAMILY_WORLD_MERCATOR : CUGEO_PROJ_FAMILY_EQUIDISTANT_CYLINDRICAL;
    injected = 1;
  }
  return code;
}

cugeo_proj_error_code cugeo_proj_host_transform_create(
    const cugeo_proj_resolution *resolution, uint32_t axes,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_host_transform **out, cugeo_proj_error *error) {
  participant = getpid();
  cugeo_proj_error_code (*real)(const cugeo_proj_resolution *, uint32_t,
      size_t, size_t, cugeo_proj_preparation_info *, cugeo_proj_host_transform **, cugeo_proj_error *) = symbol("cugeo_proj_host_transform_create");
  cugeo_proj_error_code code = real(resolution, axes, memory_budget_bytes, retained_input_bytes, memory_info, out, error);
  if (!code) forward = *out;
  return code;
}

cugeo_proj_error_code cugeo_proj_host_transform_create_inverse(
    const cugeo_proj_host_transform *source,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,  cugeo_proj_host_transform **out,
    cugeo_proj_error *error) {
  participant = getpid();
  ++inverses;
  wrong_inverse_source += source != forward;
  cugeo_proj_error_code (*real)(const cugeo_proj_host_transform *,
      size_t, size_t, cugeo_proj_preparation_info *, cugeo_proj_host_transform **, cugeo_proj_error *) = symbol("cugeo_proj_host_transform_create_inverse");
  cugeo_proj_error_code code = real(source, memory_budget_bytes, retained_input_bytes, memory_info, out, error);
  if (!code) inverse = *out;
  return code;
}

cugeo_proj_error_code cugeo_proj_host_transform_certify_rectangle(
    const cugeo_proj_host_transform *owner, double a, double b, double c, double d,
    cugeo_proj_error *error) {
  participant = getpid();
  cugeo_proj_error_code (*real)(const cugeo_proj_host_transform *, double, double,
      double, double, cugeo_proj_error *) = symbol("cugeo_proj_host_transform_certify_rectangle");
  cugeo_proj_error_code code = real(owner, a, b, c, d, error);
  int point = a == c && b == d;
  int line = !point && (a == c || b == d);
  if (!code && !injected &&
      ((owner == forward && mode("forward_certificate")) ||
       (owner == inverse && mode("inverse_certificate")) ||
       (owner == inverse && line && mode("border_certificate")))) {
    injected = 1;
    code = CUGEO_PROJ_UNSUPPORTED;
    error->code = code;
  }
  if (!code) {
    if (domain_count == sizeof(domains)/sizeof(*domains)) abort();
    domains[domain_count++] = (domain){owner, a, b, c, d};
  }
  FILE *file = report();
  fprintf(file, "{\"event\":\"certificate\",\"pid\":%ld,\"inverse\":%d,\"bounds\":[%.17g,%.17g,%.17g,%.17g],\"code\":%u}\n",
          (long)getpid(), owner == inverse, a, b, c, d, (unsigned)code);
  fclose(file);
  return code;
}

static double *ordinate(const cugeo_proj_buffer *buffer, size_t row) {
  return (double *)((char *)buffer->data + buffer->offset_bytes + row*buffer->stride_bytes);
}

static int forward_image(double x, double y) {
  for (size_t i = 0; i < forward_point_count; ++i)
    if (forward_points[i][0] == x && forward_points[i][1] == y) return 1;
  return 0;
}

cugeo_proj_error_code cugeo_proj_host_transform_3d(
    const cugeo_proj_host_transform *owner, const cugeo_proj_transform_io_3d *io, size_t memory_budget_bytes, size_t retained_input_bytes, cugeo_proj_preparation_info *memory_info,
    cugeo_proj_error *error) {
  participant = getpid();
  cugeo_proj_error_code (*real)(const cugeo_proj_host_transform *,
      const cugeo_proj_transform_io_3d *, size_t, size_t, cugeo_proj_preparation_info *, cugeo_proj_error *) = symbol("cugeo_proj_host_transform_3d");
  domain bounds = {owner, INFINITY, INFINITY, -INFINITY, -INFINITY};
  int initial_check = 1;
  for (size_t i = 0; i < io->x.count; ++i) {
    double x = *ordinate(&io->x, i), y = *ordinate(&io->y, i);
    bounds.a = fmin(bounds.a, x); bounds.c = fmax(bounds.c, x);
    bounds.b = fmin(bounds.b, y); bounds.d = fmax(bounds.d, y);
    if (owner == inverse) {
      initial_check &= forward_image(x, y);
      domain point = {owner, x, y, x, y};
      ++checked_points;
      uncovered_points += !certified(&point);
    }
  }
  int line = (bounds.a != bounds.c || bounds.b != bounds.d) &&
             (bounds.a == bounds.c || bounds.b == bounds.d);
  /* Forward images are discrete inverse-check inputs; collinearity alone
   * does not turn their batches into complete continuous border domains. */
  int border = line && !initial_check;
  const char *leg = owner == inverse ? (border ? "border_inverse" : "inverse") :
                    (border_forward ? "border_forward" : "forward");
  if (owner == inverse && border) {
    ++checked_lines;
    uncovered_lines += !certified(&bounds);
  }
  cugeo_proj_error_code code = real(owner, io, memory_budget_bytes, retained_input_bytes, memory_info, error);
  if (!code && owner == forward && !border_forward) {
    for (size_t i = 0; i < io->x.count; ++i) {
      if (forward_point_count == sizeof(forward_points)/sizeof(*forward_points)) abort();
      forward_points[forward_point_count][0] = *ordinate(&io->out_x, i);
      forward_points[forward_point_count++][1] = *ordinate(&io->out_y, i);
    }
  }
  const char *requested_leg = getenv("CUGEO_GRID_GUARD_LEG");
  if (!code && !injected && requested_leg && strcmp(requested_leg, leg) == 0 &&
      (mode("status") || mode("nonfinite") || mode("recovery"))) {
    size_t first = getenv("CUGEO_GRID_GUARD_ALL") ? 0 : io->x.count-1;
    for (size_t i = first; i < io->x.count; ++i) {
      if (mode("status"))
        io->status.data[io->status.offset_bytes+i*io->status.stride_bytes] = CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
      else
        *ordinate(&io->out_x, i) = mode("recovery") ? DBL_MAX : NAN;
    }
    injected = 1;
  }
  border_forward = owner == inverse && border;
  return code;
}

__attribute__((destructor)) static void finish(void) {
  if (participant != getpid()) return;
  FILE *file = report();
  fprintf(file, "{\"event\":\"summary\",\"pid\":%ld,\"selections\":%zu,\"inverses\":%zu,\"wrong_inverse_source\":%zu,"
          "\"checked_points\":%zu,\"checked_lines\":%zu,\"uncovered_points\":%zu,\"uncovered_lines\":%zu,\"injected\":%d}\n",
          (long)getpid(), selections, inverses, wrong_inverse_source, checked_points, checked_lines,
          uncovered_points, uncovered_lines, injected);
  fclose(file);
}
