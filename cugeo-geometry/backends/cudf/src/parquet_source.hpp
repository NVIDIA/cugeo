// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context_core.hpp"
#include "ref_counted.hpp"
#include "source_metadata.hpp"

#include <memory>
#include <memory_resource>

namespace cugeo::geometry::cudf::detail {
// Open datasources plus the Parquet footers parsed once when the source was
// opened. Every projected read of this source reuses both, so a footer is
// parsed once per file per source handle. Defined in
// parquet_source_internal.hpp.
struct ParquetOpenedDataset;
}

struct cugeo_geometry_cudf_parquet_source final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_parquet_source(
      std::pmr::memory_resource*, cugeo_geometry_cudf_context*,
      cugeo::geometry::cudf::detail::SourceTableMetadata,
      std::shared_ptr<cugeo::geometry::cudf::detail::ParquetOpenedDataset>);

  cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource();
  }
  cugeo::geometry::cudf::detail::SourceTableMetadata const& metadata() const noexcept {
    return metadata_;
  }
  cugeo::geometry::cudf::detail::ParquetOpenedDataset const& dataset() const noexcept {
    return *dataset_;
  }

 private:
  void destroy() noexcept override;
  cugeo_geometry_cudf_context* context_{};
  std::uint64_t creator_pid_{};
  cugeo::geometry::cudf::detail::SourceTableMetadata metadata_;
  std::shared_ptr<cugeo::geometry::cudf::detail::ParquetOpenedDataset> dataset_;
};
