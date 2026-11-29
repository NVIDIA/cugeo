// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <link.h>
#endif

#include <cugeo/geometry/cudf/api.h>
#include <cugeo/geometry/cudf/arrow_c_abi.h>
#include <cugeo/geometry/cudf/build_identity.h>
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
#include <cugeo/geometry/cudf/native_authority.h>
#endif

#include <string.h>
#include <stdint.h>

#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
/* 1 when the build identity holds a record of `kind` whose version is `name`
 * and whose identity is nonzero. */
static int sdk_record_matches(const cugeo_geometry_cudf_build_identity_info *info,
                              cugeo_geometry_cudf_build_component_kind kind, const char *name) {
    uint32_t index;
    for (index = 0; index < info->component_count; ++index) {
        const cugeo_geometry_cudf_build_component *record = &info->components[index];
        size_t byte;
        unsigned nonzero = 0u;
        if (record->component_kind != kind) continue;
        if (record->version.size != strlen(name) ||
            memcmp(record->version.data, name, strlen(name)) != 0) {
            return 0;
        }
        for (byte = 0; byte < sizeof(record->identity.bytes); ++byte) {
            nonzero |= record->identity.bytes[byte];
        }
        return nonzero != 0u;
    }
    return 0;
}
#endif

#if defined(__linux__)
static int find_cugeo_geometry_cudf(struct dl_phdr_info *info, size_t size, void *state) {
    int *found = (int *)state;
    (void)size;
    if (info->dlpi_name != NULL) {
        const char *base = strrchr(info->dlpi_name, '/');
        base = base != NULL ? base + 1 : info->dlpi_name;
        if (strcmp(base, "libcugeo_geometry_cudf.so") == 0) {
            *found = 1;
            return 1;
        }
    }
    return 0;
}
#endif

int main(void) {
    if (CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND != CUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND ||
        strcmp(CUGEO_GEOMETRY_CUDF_BUILD_MODE, CUGEO_GEOMETRY_CUDF_EXPECT_BUILD_MODE) != 0) return 17;

    cugeo_geometry_cudf_execution_input input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    cugeo_geometry_cudf_geometry_occurrences occurrences = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geometry_occurrences);
    if (input.geometry_occurrences != NULL || occurrences.source != NULL ||
        occurrences.storage_owner != NULL || occurrences.struct_size != sizeof(occurrences)) return 20;
    input.geometry_occurrences = &occurrences;
    if ((const void *)input.geometry_occurrences != (const void *)&occurrences) return 21;

    cugeo_geometry_cudf_build_identity_info public_identity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
    cugeo_geometry_cudf_diagnostic public_diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    if (cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64,
          &public_identity, &public_diagnostic) != CUGEO_GEOMETRY_CUDF_SUCCESS) return 15;
    if (memcmp(public_identity.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64) != 0) return 16;

    const char *spatial_contract = cugeo_geometry_cudf_spatial_contract_digest();
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
    if (spatial_contract == NULL || strlen(spatial_contract) != 64u) return 14;
#else
    if (spatial_contract != NULL) return 14;
#endif
    cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    struct cugeo_geometry_cuda_context *spatial = (struct cugeo_geometry_cuda_context *)(uintptr_t)1u;
    cugeo_geometry_cudf_status borrow_expected;
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
    borrow_expected = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
#else
    borrow_expected = CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
#endif
    uint64_t released = UINT64_MAX;
    cugeo_geometry_cudf_status (*trim)(int32_t, uint64_t *, cugeo_geometry_cudf_diagnostic *) = cugeo_geometry_cudf_io_pinned_cache_trim;
    if (trim(-1, &released, &diagnostic) != borrow_expected ||
        released != 0 || diagnostic.status != borrow_expected) return 13;
    if (cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(NULL, &spatial, &diagnostic) !=
            borrow_expected ||
        spatial != NULL || diagnostic.status != borrow_expected) {
        return 9;
    }
    if (cugeo_geometry_cudf_context_order_cudf_producer(NULL, 0, &diagnostic) != borrow_expected ||
        diagnostic.status != borrow_expected) return 12;
    if (cugeo_geometry_cudf_context_bind_input_stream(NULL, 1, &diagnostic) != borrow_expected ||
        diagnostic.status != borrow_expected) return 12;
    struct ArrowArray array = {0};
    if (diagnostic.struct_size != sizeof(cugeo_geometry_cudf_diagnostic) ||




        CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY != 18 ||
        CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY != 4 ||
        CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_SHA256[0] == '\0' ||
        CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND < 0 ||
        CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND > 1 || array.release != NULL) {
        return 1;
    }
    if (cugeo_geometry_cudf_table_import_provider_spatial(NULL, NULL, NULL, &diagnostic) !=
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) {
        return 5;
    }
    {
        cugeo_geometry_cudf_table *output = (cugeo_geometry_cudf_table *)(uintptr_t)1u;
        cugeo_geometry_cudf_status expected;
        diagnostic = (cugeo_geometry_cudf_diagnostic)CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
        expected = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
#else
        expected = CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
#endif
        diagnostic = (cugeo_geometry_cudf_diagnostic)CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
        if (cugeo_geometry_cudf_table_import_provider_spatial(
                NULL, (const cugeo_geometry_cudf_provider_spatial_table_desc *)(uintptr_t)1u,
                &output, &diagnostic) != expected ||
            output != NULL || diagnostic.status != expected) {
            return 7;
        }
    }
    {
        cugeo_geometry_cudf_table *output = (cugeo_geometry_cudf_table *)(uintptr_t)1u;
        const cugeo_geometry_cudf_table_desc *hostile = (const cugeo_geometry_cudf_table_desc *)(uintptr_t)1u;
        cugeo_geometry_cudf_status expected;
        diagnostic = (cugeo_geometry_cudf_diagnostic)CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
        expected = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
#else
        expected = CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
#endif
        if (cugeo_geometry_cudf_table_import(NULL, hostile, &output, &diagnostic) != expected ||
            output != NULL || diagnostic.status != expected) {
            return 6;
        }
    }
    {
        cugeo_geometry_cudf_result *batch = (cugeo_geometry_cudf_result *)(uintptr_t)1u;
        cugeo_geometry_cudf_status expected;
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
        expected = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
#else
        expected = CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
#endif
        diagnostic = (cugeo_geometry_cudf_diagnostic)CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
        cugeo_geometry_cudf_result_stream_release(NULL);
        if (cugeo_geometry_cudf_result_stream_next(NULL, &batch, &diagnostic) != expected || batch != NULL ||
            diagnostic.status != expected) {
            return 10;
        }
    }
    if (strcmp(CUGEO_GEOMETRY_CUDF_VERSION, "0.1.0") != 0) {
        return 2;
    }
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
    {
        cugeo_geometry_cudf_build_identity_info identity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
        diagnostic = (cugeo_geometry_cudf_diagnostic)CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
        if (strcmp(CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER, "cuda-cpp") != 0 ||
            strcmp(CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE, "postgis:3.6.4:geometry:xy") != 0 ||
            cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &identity, &diagnostic) != CUGEO_GEOMETRY_CUDF_SUCCESS ||
            !sdk_record_matches(&identity, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER, CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER) ||
            !sdk_record_matches(&identity, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE, CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE)) {
            return 4;
        }
    }
#endif
#if defined(__linux__)
    {
        const struct { const char *name; int expected; } cases[] = {
            {NULL, 0}, {"", 0}, {"libcugeo_geometry_cudf.so", 1},
            {"/lib/libcugeo_geometry_cudf.so", 1}, {"/lib/libcugeo_geometry_cudf.so.1", 0},
            {"/lib/notlibcugeo_geometry_cudf.so", 0},
            {"/libcugeo_geometry_cudf.so/other.so", 0}, {"/lib/libcugeo_geometry_cudf.so/", 0}
        };
        size_t index;
        for (index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
            struct dl_phdr_info info = {0};
            int found = 0;
            info.dlpi_name = cases[index].name;
            if (find_cugeo_geometry_cudf(&info, sizeof(info), &found) != cases[index].expected ||
                found != cases[index].expected) return 11;
        }
    }
    {
        int found = 0;
        (void)dl_iterate_phdr(find_cugeo_geometry_cudf, &found);
        if (!found) {
            return 3;
        }
    }
#endif
    return 0;
}
