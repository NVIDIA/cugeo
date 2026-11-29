// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the binding of Velox-cuDF's output resource for SDK sessions, and
// opening a session over it.
// Does not own: the SDK allocator bridge or sessions (cudf-interop), pool
// policy or plan admission.
#pragma once
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <memory>

namespace cugeo::geometry::velox {
// Describes Velox-cuDF's output resource and keeps it for every later SDK
// session; the kept copy holds a pooled resource alive after unregisterCudf
// until unbindEngineResource is called.
// registerCuGeo calls it. Throws std::logic_error before registerCudf.
void bindEngineResource();
// Releases only the global binding. Existing owning resources, sessions and
// children retain their lifetime. Further lookups require binding again.
void unbindEngineResource();
// The resource bound last. Throws std::logic_error while unbound.
cudf_interop::engine_resource engineResource();
// Opens an SDK session over engineResource(). Raises what checkSpatial maps
// the open status to: a managed resource is RefusalClass::MissingCapability.
std::unique_ptr<cudf_interop::spatial_session> openSession(const cudf_interop::session_options&);
} // namespace cugeo::geometry::velox
