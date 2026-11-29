// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "provider_lifecycle.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail {

class PartitionCache final {
 public:
  // A geometry storage lease whose release fails goes to retained_leases:
  // the account of context's native state.
  PartitionCache(cugeo_geometry_cudf_context* context, RetainedLeases retained_leases);
  PartitionCache(PartitionCache const&) = delete;
  PartitionCache& operator=(PartitionCache const&) = delete;
  ~PartitionCache();

  // Appends `table`, the next partition (first dataset row `first`), once
  // the work producing it is ordered on `stream`. False, keeping nothing of
  // it, when the table has a host-resident column or a geometry other than
  // CugeoGeometryCuda's; CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED when neither host memory nor the
  // spill file can hold it.
  [[nodiscard]] bool store(cugeo_geometry_cudf_table* table, std::uint64_t first, ::cuda::stream_ref stream);
  // A new table (one reference) equal to stored partition `index`, its bytes
  // ready on `stream`. rmm::out_of_memory, or a StatusError whose status
  // status_exhausts_resources, when its device storage does not fit.
  [[nodiscard]] cugeo_geometry_cudf_table* restore(std::size_t index, ::cuda::stream_ref stream);

  [[nodiscard]] std::size_t partitions() const noexcept;
  [[nodiscard]] std::uint64_t first_row(std::size_t index) const;
  // Bytes stored, the part held in host memory, partitions restored and
  // time spent storing and restoring.
  [[nodiscard]] std::uint64_t bytes() const noexcept;
  [[nodiscard]] std::uint64_t host_bytes() const noexcept;
  [[nodiscard]] std::uint64_t restores() const noexcept;
  [[nodiscard]] double store_ms() const noexcept;
  [[nodiscard]] double restore_ms() const noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}
