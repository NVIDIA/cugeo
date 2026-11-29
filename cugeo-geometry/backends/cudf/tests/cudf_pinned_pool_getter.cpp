// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Creates libcudf's default pinned memory resource and exits: the process
// cudf_pinned_pool_getter.sanitizer.cmake runs under leak checking to show whether the
// linked cuDF still leaks that resource's pool reservation.
#include <cudf/utilities/pinned_memory.hpp>

int main() { (void)::cudf::get_pinned_memory_resource(); }
