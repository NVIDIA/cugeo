/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */

#include <stdlib.h>
#include "cugeo/proj/crs.h"

uint32_t cugeo_proj_abi_version(void) {
  return CUGEO_PROJ_ABI_VERSION - 1u;
}

/* The ABI must be checked before any version-dependent CRS or plan call. */
uint32_t cugeo_proj_crs_create(const char *request, size_t memory_budget_bytes,
                              size_t retained_input_bytes,
                              cugeo_proj_preparation_info *memory_info, cugeo_proj_crs **output,
                              cugeo_proj_error *error) {
  (void)request;
  (void)memory_budget_bytes;
  (void)retained_input_bytes;
  (void)memory_info;
  (void)output;
  (void)error;
  _Exit(91);
}

cugeo_proj_error_code cugeo_proj_plan_create_crs(const cugeo_proj_crs_plan_options *options,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,
                                               cugeo_proj_plan **output, cugeo_proj_error *error) {
  (void)options;
  (void)memory_budget_bytes;
  (void)retained_input_bytes;
  (void)memory_info;
  (void)output;
  (void)error;
  _Exit(92);
}
