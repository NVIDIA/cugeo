/*
 * SPDX-FileCopyrightText: Copyright The Apache Software Foundation
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Apache Arrow C ABI declarations below are adapted from Apache Arrow 22.0.0
 * cpp/src/arrow/c/abi.h.
 */
#ifndef CUGEO_PROJ_ARROW_H
#define CUGEO_PROJ_ARROW_H
#include "cugeo/proj/proj.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
struct ArrowSchema {
  const char* format; const char* name; const char* metadata; int64_t flags;
  int64_t n_children; struct ArrowSchema** children; struct ArrowSchema* dictionary;
  void (*release)(struct ArrowSchema*); void* private_data;
};
struct ArrowArray {
  int64_t length; int64_t null_count; int64_t offset; int64_t n_buffers;
  int64_t n_children; const void** buffers; struct ArrowArray** children;
  struct ArrowArray* dictionary; void (*release)(struct ArrowArray*); void* private_data;
};
#endif

#ifndef ARROW_C_DEVICE_DATA_INTERFACE
#define ARROW_C_DEVICE_DATA_INTERFACE
typedef int32_t ArrowDeviceType;
#define ARROW_DEVICE_CPU 1
#define ARROW_DEVICE_CUDA 2
#define ARROW_DEVICE_CUDA_HOST 3
#define ARROW_DEVICE_OPENCL 4
#define ARROW_DEVICE_VULKAN 7
#define ARROW_DEVICE_METAL 8
#define ARROW_DEVICE_VPI 9
#define ARROW_DEVICE_ROCM 10
#define ARROW_DEVICE_ROCM_HOST 11
#define ARROW_DEVICE_EXT_DEV 12
#define ARROW_DEVICE_CUDA_MANAGED 13
#define ARROW_DEVICE_ONEAPI 14
#define ARROW_DEVICE_WEBGPU 15
#define ARROW_DEVICE_HEXAGON 16
struct ArrowDeviceArray {
  struct ArrowArray array; int64_t device_id; ArrowDeviceType device_type;
  void* sync_event; int64_t reserved[3];
};
#endif

typedef struct cugeo_proj_arrow_binding cugeo_proj_arrow_binding;

/* Consumes all six Arrow structures on success using the Arrow move rule:
 * their release members become NULL. Coordinates use a nullable +s struct
 * with exactly two non-nullable f64 ("g") children. Status is uint8 ("C"). */
cugeo_proj_error_code cugeo_proj_arrow_binding_create(
    struct ArrowSchema* input_schema, struct ArrowDeviceArray* input,
    struct ArrowSchema* output_schema, struct ArrowDeviceArray* output,
    struct ArrowSchema* status_schema, struct ArrowDeviceArray* status,
    cugeo_proj_arrow_binding** out, cugeo_proj_error* error);

/* Waits on every non-NULL CUDA sync_event in the caller stream before enqueue.
 * The binding, prepared transform, workspace, arrays, and stream remain live
 * until execution completion. */
cugeo_proj_error_code cugeo_proj_arrow_enqueue(
    cugeo_proj_arrow_binding* binding, const cugeo_proj_prepared* prepared,
    cugeo_proj_workspace* workspace, uintptr_t stream,
    cugeo_proj_execution** out, cugeo_proj_error* error);

void cugeo_proj_arrow_binding_release(cugeo_proj_arrow_binding* binding);

#ifdef __cplusplus
}
#endif
#endif
