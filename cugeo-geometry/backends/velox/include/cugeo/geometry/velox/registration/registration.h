// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: embedding entry point for immutable cuGeo factories.
// Does not own: query state, Velox-cuDF global initialization or shutdown.
#pragma once
namespace cugeo::geometry::velox {
// Call once after each registerCudf(), before creating tasks; it binds
// Velox-cuDF's output resource as the SDK's device resource. The embedding owns
// retiring tasks and output, then unbindEngineResource() and unregisterCudf(),
// on success and failure, including a failure of registerCuGeo().
void registerCuGeo();
} // namespace cugeo::geometry::velox
