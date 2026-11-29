// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"

#include <cstdint>

extern "C" std::uint64_t wkb_test_d2h_bytes() {
    return cugeo::geometry::cuda::test_support::device_to_host_copies().bytes;
}

extern "C" std::uint64_t wkb_test_d2h_copies() {
    return cugeo::geometry::cuda::test_support::device_to_host_copies().copies;
}
