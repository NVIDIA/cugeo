// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nvtx3/nvToolsExt.h>
extern "C" void cugeo_physical_range_push(const char *name) { nvtxRangePushA(name); }
extern "C" void cugeo_physical_range_pop() { nvtxRangePop(); }
