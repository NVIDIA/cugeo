// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The owner of every device allocation cugeo-proj makes. A NULL resource is
// the built-in allocator: cudaMalloc and cudaFree, with uploads and zeroing
// ordered on the legacy default stream. A caller resource allocates through
// its callbacks and orders uploads and zeroing on its stream. Functions
// returning int return a cugeo_proj_native_status.
#pragma once

#include "cugeo/proj/proj.h"

#include <cstddef>
#include <cstdint>

extern "C" {

int cugeo_proj_device_resource_create_impl(
    const cugeo_proj_device_resource_options *options,
    cugeo_proj_device_resource **out, char *message, size_t capacity);
// Returns `resource`. NULL is returned unchanged.
cugeo_proj_device_resource *cugeo_proj_device_resource_retain(
    cugeo_proj_device_resource *resource);
// Drops one reference; the last runs the release callback. NULL is ignored.
void cugeo_proj_device_resource_drop(cugeo_proj_device_resource *resource);
// INVALID when the resource belongs to another context, CAPTURE when its
// stream is capturing. A NULL resource is always admitted.
int cugeo_proj_device_resource_admit(const cugeo_proj_device_resource *resource,
                                     uintptr_t context, char *message,
                                     size_t capacity);
// Unique for the life of the process; 0 for the built-in allocator.
uint64_t cugeo_proj_device_resource_identity(
    const cugeo_proj_device_resource *resource);
// The resource's stream, or 0 for the built-in allocator.
uintptr_t cugeo_proj_device_resource_stream(
    const cugeo_proj_device_resource *resource);

// CUGEO_PROJ_DEVICE_ALIGNMENT-aligned and usable on any stream: a caller
// resource's stream is synchronized after its allocate callback. Zero bytes
// yields NULL and succeeds.
int cugeo_proj_device_allocate(const cugeo_proj_device_resource *resource,
                               size_t bytes, void **out, char *message,
                               size_t capacity);
// `bytes` is the size passed to cugeo_proj_device_allocate. NULL is ignored.
void cugeo_proj_device_deallocate(const cugeo_proj_device_resource *resource,
                                  void *pointer, size_t bytes);
// Allocates `bytes` and copies `host` into them before returning.
int cugeo_proj_device_upload(const cugeo_proj_device_resource *resource,
                             const void *host, size_t bytes, void **out,
                             char *message, size_t capacity);
// Zeroes `bytes` at `device` before returning.
int cugeo_proj_device_zero(const cugeo_proj_device_resource *resource,
                           void *device, size_t bytes, char *message,
                           size_t capacity);

}  // extern "C"
