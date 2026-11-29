// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Preloaded (LD_PRELOAD) into a test process, reports every device as lacking
 * pageable memory access: cudaDeviceGetAttribute answers
 * cudaDevAttrPageableMemoryAccess with 0 and passes every other attribute to
 * the CUDA runtime. cugeo_geometry_cudf_test_pageable_access_queries returns how many
 * times the attribute was asked, so a test can show the image consulted it.
 *
 * The runtime is the loaded libcudart of this toolkit's major version, found
 * in global scope or, when the process loaded it RTLD_LOCAL (as a Python
 * extension's dependency is), by soname. Without one the process aborts: an
 * error answered in its place would surface as a failure of the library under
 * test. */
#define _GNU_SOURCE
#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

typedef cudaError_t (*attribute_query)(int *, enum cudaDeviceAttr, int);

static atomic_ullong queries;

static attribute_query runtime_query(void) {
    attribute_query next = (attribute_query)dlsym(RTLD_NEXT, "cudaDeviceGetAttribute");
    if (next != NULL) return next;
    char soname[32];
    snprintf(soname, sizeof soname, "libcudart.so.%d", CUDART_VERSION / 1000);
    void *runtime = dlopen(soname, RTLD_NOW | RTLD_NOLOAD);
    if (runtime != NULL) {
        next = (attribute_query)dlsym(runtime, "cudaDeviceGetAttribute");
        dlclose(runtime);
    }
    if (next == NULL) {
        fprintf(stderr, "pageable_access_off: no loaded %s defines cudaDeviceGetAttribute\n",
                soname);
        abort();
    }
    return next;
}

cudaError_t cudaDeviceGetAttribute(int *value, enum cudaDeviceAttr attribute, int device) {
    if (attribute == cudaDevAttrPageableMemoryAccess) {
        atomic_fetch_add(&queries, 1);
        if (value == NULL) return cudaErrorInvalidValue;
        *value = 0;
        return cudaSuccess;
    }
    return runtime_query()(value, attribute, device);
}

unsigned long long cugeo_geometry_cudf_test_pageable_access_queries(void) {
    return atomic_load(&queries);
}
