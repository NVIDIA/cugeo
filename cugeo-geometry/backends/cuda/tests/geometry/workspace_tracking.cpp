// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "workspace_tracking.hpp"

thread_local size_t workspace_tracking::remaining = std::numeric_limits<size_t>::max();

void* operator new(std::size_t bytes) {
    if (bytes > workspace_tracking::remaining) throw std::bad_alloc();
    if (void* p = std::malloc(bytes ? bytes : 1)) {
        if (workspace_tracking::remaining != std::numeric_limits<size_t>::max())
            workspace_tracking::remaining -= bytes;
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
