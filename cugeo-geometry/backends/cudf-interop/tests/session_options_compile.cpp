// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: which session_options initializers compile. SESSION_OPTIONS_CASE 0 is
// the designated form and compiles; 1 to 4 must not: limits alone in the
// positional order of a layout without a profile (constant and run-time
// values), an omitted .profile, and an integer profile.
// Does not own: what the SDK does with the options.
#include <cugeo/geometry/cudf_interop/contracts/session_options.hpp>

namespace interop = cugeo::geometry::cudf_interop;
#if SESSION_OPTIONS_CASE == 0
const interop::session_options options{.profile = interop::postgis, .device_bytes = 64ull << 20,
                                       .host_bytes = 8ull << 20, .page_rows = 16, .point_tile = 128,
                                       .work_per_launch = 4096};
#elif SESSION_OPTIONS_CASE == 1
const interop::session_options options{64ull << 20, 8ull << 20, 16};
#elif SESSION_OPTIONS_CASE == 2
uint64_t limit = 16;
const interop::session_options options{limit, limit, limit};
#elif SESSION_OPTIONS_CASE == 3
const interop::session_options options{.device_bytes = 64ull << 20, .host_bytes = 8ull << 20, .page_rows = 16,
                                       .point_tile = 128, .work_per_launch = 4096};
#elif SESSION_OPTIONS_CASE == 4
const interop::session_options options{.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS, .device_bytes = 64ull << 20,
                                       .host_bytes = 8ull << 20, .page_rows = 16, .point_tile = 128,
                                       .work_per_launch = 4096};
#endif

int main() { return options.page_rows == 16 ? 0 : 1; }
