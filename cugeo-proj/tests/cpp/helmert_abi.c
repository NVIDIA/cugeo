// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/helmert.h>

#include <stddef.h>

_Static_assert(sizeof(cugeo_proj_helmert_plan_v1) == 280,
               "legacy Helmert plan layout changed");
_Static_assert(sizeof(cugeo_proj_helmert_io_v1) == 528,
               "legacy Helmert IO layout changed");
_Static_assert(offsetof(cugeo_proj_helmert_io_v1, input_validity) == 392,
               "legacy Helmert validity layout changed");
_Static_assert(offsetof(cugeo_proj_helmert_io_v1, has_output_validity) == 524,
               "legacy Helmert validity flag layout changed");

static void require_symbols(void) {
  (void)&cugeo_proj_helmert_enqueue_v1;
  (void)&cugeo_proj_helmert_enqueue_with_event_v1;
  (void)&cugeo_proj_helmert_completion_query_v1;
  (void)&cugeo_proj_helmert_completion_wait_v1;
  (void)&cugeo_proj_helmert_prepare_cuda_v1;
  (void)&cugeo_proj_helmert_prepared_release_v1;
  (void)&cugeo_proj_helmert_workspace_create_v1;
  (void)&cugeo_proj_helmert_workspace_release_v1;
  (void)&cugeo_proj_helmert_enqueue_prepared_v1;
  (void)&cugeo_proj_helmert_execution_query_v1;
  (void)&cugeo_proj_helmert_execution_wait_v1;
  (void)&cugeo_proj_helmert_execution_release_v1;
}

int main(void) {
  require_symbols();
  return 0;
}
