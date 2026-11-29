// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context_core.hpp"
#include "ref_counted.hpp"

#include <memory>
#include <memory_resource>

namespace cugeo::geometry::cudf::detail {
// The declared mapping, the column records and the file's text columns,
// resident on the device from open to the source's final release. Defined in
// csv_source.cpp.
struct CsvOpened;
}

struct cugeo_geometry_cudf_csv_source final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_csv_source(std::pmr::memory_resource*, cugeo_geometry_cudf_context*,
                   std::unique_ptr<cugeo::geometry::cudf::detail::CsvOpened>);
  ~cugeo_geometry_cudf_csv_source() override;

  std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource();
  }

  cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  cugeo::geometry::cudf::detail::CsvOpened const& opened() const noexcept {
    return *opened_;
  }

 private:
  void destroy() noexcept override;
  cugeo_geometry_cudf_context* context_{};
  std::uint64_t creator_pid_{};
  std::unique_ptr<cugeo::geometry::cudf::detail::CsvOpened> opened_;
};
