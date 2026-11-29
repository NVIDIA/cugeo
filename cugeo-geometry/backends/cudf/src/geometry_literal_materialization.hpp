// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "program_execution_schema.hpp"

#include <cugeo/geometry/cuda/api.h>

namespace cugeo::geometry::cudf::detail {

// Move-only owner for one provider geometry materialized from an authenticated
// GeometryWkt program literal. CugeoGeometryCuda copies the parsed host spans during
// upload, so the returned handle is self-contained.
class MaterializedGeometryLiteral final {
 public:
  MaterializedGeometryLiteral() = default;
  explicit MaterializedGeometryLiteral(cugeo_geometry_cuda_geometry* value) noexcept
      : value_(value) {}
  MaterializedGeometryLiteral(MaterializedGeometryLiteral const&) = delete;
  MaterializedGeometryLiteral& operator=(MaterializedGeometryLiteral const&) = delete;
  MaterializedGeometryLiteral(MaterializedGeometryLiteral&& other) noexcept
      : value_(other.value_) { other.value_ = nullptr; }
  MaterializedGeometryLiteral& operator=(MaterializedGeometryLiteral&& other) noexcept {
    if (this == &other) return *this;
    if (value_ != nullptr) cugeo_geometry_cuda_geometry_release(value_);
    value_ = other.value_;
    other.value_ = nullptr;
    return *this;
  }
  ~MaterializedGeometryLiteral() {
    if (value_ != nullptr) cugeo_geometry_cuda_geometry_release(value_);
  }

  [[nodiscard]] cugeo_geometry_cuda_geometry* get() const noexcept { return value_; }

 private:
  cugeo_geometry_cuda_geometry* value_{};
};

[[nodiscard]] MaterializedGeometryLiteral materialize_geometry_literal(
    cugeo_geometry_cuda_context* context, ProgramExecutionSchema const& schema,
    ProgramGeometryLiteral const& literal);

}
