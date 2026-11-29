// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "execution_binding.hpp"

#include <cstddef>
#include <cstdint>

namespace cudf {
class column_view;
}

namespace cugeo::geometry::cudf::detail {

struct NativeOrdinaryField;
struct GeometryRejections;

struct ResolvedNativeField final {
  BoundFieldKind kind{};
  ::cudf::column_view const* ordinary{};
  VerifiedGeometryFacts const* geometry{};
  std::uintptr_t borrowed_provider_token{};
  // A geometry field's rows its decode admitted as NULL rows, or null.
  GeometryRejections const* rejections{};
};

[[nodiscard]] BindingNativeOps const& real_binding_native_ops() noexcept;

// The returned pointers/tokens are borrowed from tables retained by `binding`
// and remain valid only while that binding is alive.
[[nodiscard]] ResolvedNativeField resolve_native_bound_field(
    ProgramTableBinding const& binding, std::size_t read_index,
    std::size_t mapping_index);

[[nodiscard]] ResolvedNativeField resolve_native_bound_field_parts(
    BoundFieldMapping const& mapping,
    std::span<NativeOrdinaryField const> ordinary_fields,
    std::span<VerifiedGeometryField const> geometry_fields);

}
