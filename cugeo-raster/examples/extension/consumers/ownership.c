/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <cugeo/raster/raster.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Observe borrowed public handle identities, forwarding every operation to the
 * actual shared core. The synchronous caller must release every created plan.
 */
typedef struct live_plan {
  cugeo_raster_plan *plan;
  struct live_plan *next;
} live_plan;
static live_plan *live;
static size_t created, released;

static void failure(void) { _Exit(90); }

cugeo_raster_error_code
cugeo_raster_plan_create(const cugeo_raster_warp_options *options,
                         cugeo_raster_plan **output,
                         cugeo_raster_error *error) {
  cugeo_raster_error_code (*next)(const cugeo_raster_warp_options *,
                                  cugeo_raster_plan **, cugeo_raster_error *);
  void *address = dlsym(RTLD_NEXT, "cugeo_raster_plan_create");
  _Static_assert(sizeof(next) == sizeof(address), "ELF function pointer ABI");
  memcpy(&next, &address, sizeof(next));
  if (!next)
    failure();
  const cugeo_raster_error_code code = next(options, output, error);
  if (code == CUGEO_RASTER_SUCCESS && output && *output) {
    for (live_plan *item = live; item; item = item->next)
      if (item->plan == *output)
        failure();
    live_plan *item = malloc(sizeof(*item));
    if (!item)
      failure();
    *item = (live_plan){*output, live};
    live = item;
    ++created;
  }
  return code;
}

void cugeo_raster_plan_release(cugeo_raster_plan *plan) {
  void (*next)(cugeo_raster_plan *);
  void *address = dlsym(RTLD_NEXT, "cugeo_raster_plan_release");
  _Static_assert(sizeof(next) == sizeof(address), "ELF function pointer ABI");
  memcpy(&next, &address, sizeof(next));
  if (!next)
    failure();
  if (plan) {
    live_plan **item = &live;
    while (*item && (*item)->plan != plan)
      item = &(*item)->next;
    if (!*item)
      failure();
    live_plan *released_plan = *item;
    *item = released_plan->next;
    free(released_plan);
    ++released;
  }
  next(plan);
}

__attribute__((destructor)) static void check(void) {
  const char *path = getenv("CUGEO_RASTER_EXAMPLE_OWNERSHIP_REPORT");
  FILE *report = path ? fopen(path, "w") : NULL;
  if (!report)
    failure();
  const int written =
      fprintf(report, "{\"created\":%zu,\"released\":%zu,\"live\":%u}\n",
              created, released, live != NULL);
  if (fclose(report) || written <= 0 || !created || live)
    failure();
}
