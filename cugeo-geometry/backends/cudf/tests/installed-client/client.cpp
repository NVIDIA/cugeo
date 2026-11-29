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

#include <string_view>
#include <cstdint>
#include <cstring>

#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
// True when the build identity holds a record of `kind` whose version is
// `name` and whose identity is nonzero.
static bool sdk_record_matches(cugeo_geometry_cudf_build_identity_info const &info,
                               cugeo_geometry_cudf_build_component_kind kind, std::string_view name) {
    for (std::uint32_t index = 0; index < info.component_count; ++index) {
        auto const &record = info.components[index];
        if (record.component_kind != kind) continue;
        std::string_view version{reinterpret_cast<char const *>(record.version.data),
                                 static_cast<std::size_t>(record.version.size)};
        unsigned nonzero = 0;
        for (auto byte : record.identity.bytes) nonzero |= byte;
        return version == name && nonzero != 0;
    }
    return false;
}
#endif

#if defined(__linux__)
static int find_cugeo_geometry_cudf(dl_phdr_info *info, std::size_t, void *state) {
    auto &found = *static_cast<bool *>(state);
    if (info->dlpi_name != nullptr) {
        std::string_view name{info->dlpi_name};
        auto slash = name.find_last_of('/');
        name = slash == std::string_view::npos ? name : name.substr(slash + 1);
        if (name == "libcugeo_geometry_cudf.so") {
            found = true;
            return 1;
        }
    }
    return 0;
}
#endif

static_assert(__cplusplus >= 202002L, "the cugeo-geometry-cudf C++ package lane requires C++20");

int main() {
    static_assert(CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND == CUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND);
    static_assert(std::string_view{CUGEO_GEOMETRY_CUDF_BUILD_MODE} == CUGEO_GEOMETRY_CUDF_EXPECT_BUILD_MODE);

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

    auto const* spatial_contract = cugeo_geometry_cudf_spatial_contract_digest();
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
    if (spatial_contract == nullptr || std::strlen(spatial_contract) != 64u) return 14;
#else
    if (spatial_contract != nullptr) return 14;
#endif
    auto table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
    ArrowDeviceArray device{};
    if (table.struct_size != sizeof(cugeo_geometry_cudf_table_desc) || device.device_id != 0) {
        return 1;
    }
    cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    struct cugeo_geometry_cuda_context *spatial = reinterpret_cast<struct cugeo_geometry_cuda_context *>(
        std::uintptr_t{1});
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
    constexpr auto borrow_expected = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
#else
    constexpr auto borrow_expected = CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
#endif
    std::uint64_t released = UINT64_MAX;
    cugeo_geometry_cudf_status (*trim)(std::int32_t, std::uint64_t *, cugeo_geometry_cudf_diagnostic *) =
        cugeo_geometry_cudf_io_pinned_cache_trim;
    if (trim(-1, &released, &diagnostic) != borrow_expected ||
        released != 0 || diagnostic.status != borrow_expected) return 13;
    if (cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(nullptr, &spatial, &diagnostic) !=
            borrow_expected ||
        spatial != nullptr || diagnostic.status != borrow_expected) {
        return 9;
    }
    if (cugeo_geometry_cudf_context_order_cudf_producer(nullptr, 0, &diagnostic) != borrow_expected ||
        diagnostic.status != borrow_expected) return 12;
    if (cugeo_geometry_cudf_context_bind_input_stream(nullptr, 1, &diagnostic) != borrow_expected ||
        diagnostic.status != borrow_expected) return 12;
    if (cugeo_geometry_cudf_table_import_provider_spatial(nullptr, nullptr, nullptr,
                                            &diagnostic) !=
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) {
        return 5;
    }
    {
        auto *output = reinterpret_cast<cugeo_geometry_cudf_table *>(std::uintptr_t{1});
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
        constexpr auto expected = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
#else
        constexpr auto expected = CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
#endif
        diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
        if (cugeo_geometry_cudf_table_import_provider_spatial(
                nullptr,
                reinterpret_cast<cugeo_geometry_cudf_provider_spatial_table_desc const *>(
                    std::uintptr_t{1}),
                &output, &diagnostic) != expected ||
            output != nullptr || diagnostic.status != expected) {
            return 8;
        }
    }
    {
        auto *output = reinterpret_cast<cugeo_geometry_cudf_table *>(std::uintptr_t{1});
        auto const *hostile =
            reinterpret_cast<cugeo_geometry_cudf_table_desc const *>(std::uintptr_t{1});
        diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
        constexpr auto expected = CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
#else
        constexpr auto expected = CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;
#endif
        if (cugeo_geometry_cudf_table_import(nullptr, hostile, &output, &diagnostic) != expected ||
            output != nullptr || diagnostic.status != expected) {
            return 6;
        }
    }
    if (std::string_view{CUGEO_GEOMETRY_CUDF_BUILD_MODE}.empty()) {
        return 2;
    }
#if defined(CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY)
    auto identity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    if (std::string_view{CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER} != "cuda-cpp" ||
        std::string_view{CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE} != "postgis:3.6.4:geometry:xy" ||
        cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &identity, &diagnostic) != CUGEO_GEOMETRY_CUDF_SUCCESS ||
        !sdk_record_matches(identity, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER, CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER) ||
        !sdk_record_matches(identity, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE, CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE)) {
        return 4;
    }
#endif
#if defined(__linux__)
    const struct { const char *name; bool expected; } cases[] = {
        {nullptr, false}, {"", false}, {"libcugeo_geometry_cudf.so", true},
        {"/lib/libcugeo_geometry_cudf.so", true}, {"/lib/libcugeo_geometry_cudf.so.1", false},
        {"/lib/notlibcugeo_geometry_cudf.so", false},
        {"/libcugeo_geometry_cudf.so/other.so", false}, {"/lib/libcugeo_geometry_cudf.so/", false}
    };
    for (auto const &entry : cases) {
        dl_phdr_info info{};
        bool matched = false;
        info.dlpi_name = entry.name;
        if (find_cugeo_geometry_cudf(&info, sizeof(info), &matched) != int(entry.expected) ||
            matched != entry.expected) return 11;
    }
    bool found = false;
    (void)dl_iterate_phdr(find_cugeo_geometry_cudf, &found);
    if (!found) {
        return 3;
    }
#endif
    return 0;
}
