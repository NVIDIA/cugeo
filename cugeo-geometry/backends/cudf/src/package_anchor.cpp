// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

namespace cugeo::geometry::cudf::detail {

// Keeps descriptor-validation builds materialized as a shared library. This is
// private and intentionally absent from the public C ABI export allowlist.
[[maybe_unused]] int package_anchor() noexcept { return 0; }

}
