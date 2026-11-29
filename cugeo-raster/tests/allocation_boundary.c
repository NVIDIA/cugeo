/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */

/* On-demand faults at public coordinate and CUDA allocator boundaries.
 * Real submissions publish their execution owner before the injected error. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "cugeo/proj/resolution.h"

static void *symbol(const char *name) {
  void *owner = dlopen(getenv("CUGEO_ALLOCATION_PROJ_LIBRARY"), RTLD_NOW | RTLD_LOCAL);
  void *result = owner ? dlsym(owner, name) : NULL;
  if (!result) abort();
  return result;
}

cugeo_proj_error_code cugeo_proj_resolution_create(const char *request,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_resolution **out, cugeo_proj_error *error) {
  typedef cugeo_proj_error_code (*create)(const char *, size_t, size_t, cugeo_proj_preparation_info *, cugeo_proj_resolution **, cugeo_proj_error *);
  typedef cugeo_proj_error_code (*explain)(const cugeo_proj_resolution *, char *, size_t, size_t *, cugeo_proj_error *);
  cugeo_proj_error_code code = ((create)symbol("cugeo_proj_resolution_create"))(request, memory_budget_bytes, retained_input_bytes, memory_info, out, error);
  const char *path = getenv("CUGEO_ALLOCATION_RECORD");
  if (code == CUGEO_PROJ_SUCCESS && path) {
    size_t length = 0;
    cugeo_proj_error detail = {.abi_size = sizeof(detail)};
    explain describe = (explain)symbol("cugeo_proj_resolution_explain");
    if (describe(*out, NULL, 0, &length, &detail) != CUGEO_PROJ_SUCCESS || !length) abort();
    char *text = malloc(length);
    if (!text || describe(*out, text, length, &length, &detail) != CUGEO_PROJ_SUCCESS) abort();
    FILE *file = fopen(path, "a");
    if (!file || fprintf(file, "{\"request\":%s,\"selected\":", request) < 0) abort();
    for (const char *p = text; *p; ++p)
      if (*p != '\n' && *p != '\r' && fputc(*p, file) == EOF) abort();
    if (fputs("}\n", file) == EOF) abort();
    if (fclose(file)) abort();
    free(text);
  }
  return code;
}

static void hold_stream(void *unused) {
  (void)unused;
  struct timespec pause = {1, 0};
  nanosleep(&pause, NULL);
}

static cugeo_proj_error_code fail_submitted(cugeo_proj_error_code code,
                                           uintptr_t stream, int submitted,
                                           cugeo_proj_error *error) {
  const char *mode = getenv("CUGEO_ALLOCATION_FAULT");
  if (!mode || strcmp(mode, "partial") || code != CUGEO_PROJ_SUCCESS || !submitted) return code;
  void *runtime = dlopen("libcudart.so.13", RTLD_NOW | RTLD_LOCAL);
  if (!runtime) runtime = dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
  int (*launch)(void *, void (*)(void *), void *) =
      runtime ? dlsym(runtime, "cudaLaunchHostFunc") : NULL;
  if (!launch || launch((void *)stream, hold_stream, NULL) != 0) abort();
  error->code = CUGEO_PROJ_PROJ_ERROR;
  snprintf(error->message, sizeof(error->message), "injected coordinate provider failure after submission");
  return CUGEO_PROJ_PROJ_ERROR;
}

static size_t live_prepared;
size_t cugeo_allocation_live_prepared(void) { return live_prepared; }

static _Thread_local int preparing;

int cudaMalloc(void **out, size_t bytes) {
  const char *mode = getenv("CUGEO_ALLOCATION_FAULT");
  if (preparing && mode && strcmp(mode, "resource") == 0) {
    *out = NULL;
    return 2;
  }
  void *runtime = dlopen("libcudart.so.13", RTLD_NOW | RTLD_LOCAL);
  if (!runtime) runtime = dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
  int (*allocate)(void **, size_t) = runtime ? dlsym(runtime, "cudaMalloc") : NULL;
  if (!allocate) abort();
  return allocate(out, bytes);
}

static cugeo_proj_error_code record_prepared(cugeo_proj_error_code code, int created) {
  if (code == CUGEO_PROJ_SUCCESS && created) ++live_prepared;
  if (code != CUGEO_PROJ_SUCCESS && created) abort();
  return code;
}

cugeo_proj_error_code cugeo_proj_prepare_cuda(
    const cugeo_proj_plan *plan, uintptr_t context, cugeo_proj_device_resource *resource,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
    cugeo_proj_prepared **out, cugeo_proj_error *error) {
  typedef cugeo_proj_error_code (*entry)(const cugeo_proj_plan *, uintptr_t,
      cugeo_proj_device_resource *, size_t, size_t, cugeo_proj_preparation_info *, cugeo_proj_prepared **, cugeo_proj_error *);
  preparing = 1;
  cugeo_proj_error_code code = ((entry)symbol("cugeo_proj_prepare_cuda"))(plan, context, resource, memory_budget_bytes, retained_input_bytes, memory_info, out, error);
  preparing = 0;
  return record_prepared(code, *out != NULL);
}

cugeo_proj_error_code cugeo_proj_route_prepare_cuda(
    const cugeo_proj_resolution *resolution, uint32_t axes, uintptr_t context,
    cugeo_proj_device_resource *resource,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,  cugeo_proj_route_prepared **out, cugeo_proj_error *error) {
  typedef cugeo_proj_error_code (*entry)(const cugeo_proj_resolution *, uint32_t,
      uintptr_t, cugeo_proj_device_resource *, size_t, size_t, cugeo_proj_preparation_info *, cugeo_proj_route_prepared **, cugeo_proj_error *);
  preparing = 1;
  cugeo_proj_error_code code = ((entry)symbol("cugeo_proj_route_prepare_cuda"))(resolution, axes, context, resource, memory_budget_bytes, retained_input_bytes, memory_info, out, error);
  preparing = 0;
  return record_prepared(code, *out != NULL);
}

void cugeo_proj_prepared_release(cugeo_proj_prepared *prepared) {
  typedef void (*entry)(cugeo_proj_prepared *);
  if (prepared) --live_prepared;
  ((entry)symbol("cugeo_proj_prepared_release"))(prepared);
}

void cugeo_proj_route_prepared_release(cugeo_proj_route_prepared *prepared) {
  typedef void (*entry)(cugeo_proj_route_prepared *);
  if (prepared) --live_prepared;
  ((entry)symbol("cugeo_proj_route_prepared_release"))(prepared);
}

cugeo_proj_error_code cugeo_proj_enqueue(
    const cugeo_proj_prepared *prepared, cugeo_proj_workspace *workspace,
    const cugeo_proj_transform_io *io, uintptr_t stream,
    cugeo_proj_execution **out, cugeo_proj_error *error) {
  typedef cugeo_proj_error_code (*entry)(const cugeo_proj_prepared *, cugeo_proj_workspace *,
      const cugeo_proj_transform_io *, uintptr_t, cugeo_proj_execution **, cugeo_proj_error *);
  cugeo_proj_error_code code = ((entry)symbol("cugeo_proj_enqueue"))(
      prepared, workspace, io, stream, out, error);
  return fail_submitted(code, stream, *out != NULL, error);
}

cugeo_proj_error_code cugeo_proj_route_enqueue(
    const cugeo_proj_route_prepared *prepared, cugeo_proj_route_workspace *workspace,
    const cugeo_proj_transform_io_3d *io, uintptr_t stream,
    cugeo_proj_route_execution **out, cugeo_proj_error *error) {
  typedef cugeo_proj_error_code (*entry)(const cugeo_proj_route_prepared *, cugeo_proj_route_workspace *,
      const cugeo_proj_transform_io_3d *, uintptr_t, cugeo_proj_route_execution **, cugeo_proj_error *);
  cugeo_proj_error_code code = ((entry)symbol("cugeo_proj_route_enqueue"))(
      prepared, workspace, io, stream, out, error);
  return fail_submitted(code, stream, *out != NULL, error);
}
