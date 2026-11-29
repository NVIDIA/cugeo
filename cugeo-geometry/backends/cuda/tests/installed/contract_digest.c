// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cuda/api.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const char* contract=cugeo_geometry_cuda_contract_digest();
    if (strcmp(EXPECTED_CONTRACT_DIGEST, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) ||
        !contract || strcmp(contract, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)) {
        fputs("installed CMake, header and library contract identities differ\n", stderr);
        return 1;
    }
    return 0;
}
