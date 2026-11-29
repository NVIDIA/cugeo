// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"

#include <stddef.h>
#include <stdint.h>

int main(void) {
    cugeo_geometry_cuda_literal_region_intersects_request request = {0};
    cugeo_geometry_cuda_diagnostic diagnostic = {0};
    request.struct_size = sizeof(request);

    diagnostic.struct_size = sizeof(diagnostic);

    cugeo_geometry_cuda_result* result = (cugeo_geometry_cuda_result*)(uintptr_t)1;
    if (sizeof(request) != 72 || offsetof(cugeo_geometry_cuda_literal_region_intersects_request,literal_row) != 16)
        return 1;
    request.literal_row = 2;
    request.first_row = 3;
    request.row_count = 5;
    if (request.struct_size != sizeof(request))
        return 2;
    if (cugeo_geometry_cuda_filter_literal_region_intersects(
            NULL, NULL, NULL, &request, &result, NULL, &diagnostic) !=
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR || result != NULL)
        return 3;
    cugeo_geometry_cuda_selected_index_telemetry telemetry = {0};
    telemetry.struct_size = sizeof(telemetry);

    cugeo_geometry_cuda_index* index = (cugeo_geometry_cuda_index*)(uintptr_t)1;
    if (sizeof(telemetry) != 152 ||
        offsetof(cugeo_geometry_cuda_selected_index_telemetry,selected_rows) != 24 ||
        offsetof(cugeo_geometry_cuda_selected_index_telemetry,retained_index_bytes) != 104)
        return 4;
    if (cugeo_geometry_cuda_index_prepare_selected(
            NULL, NULL, NULL, NULL, &index, &telemetry, NULL, &diagnostic) !=
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR || index != NULL)
        return 5;
    return 0;
}
