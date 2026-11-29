// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "ref_counted.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>

#include <cstdint>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail {

class PreparedGeometryState;

// One execution's hold on an object's retained index: the index stays
// retained, and eviction leaves it, until the lease ends.
class PreparedIndexLease final {
 public:
  PreparedIndexLease() = default;
  PreparedIndexLease(PreparedIndexLease const&) = delete;
  PreparedIndexLease& operator=(PreparedIndexLease const&) = delete;
  PreparedIndexLease(PreparedIndexLease&& other) noexcept;
  PreparedIndexLease& operator=(PreparedIndexLease&& other) noexcept;
  ~PreparedIndexLease();

  [[nodiscard]] bool held() const noexcept { return state_ != nullptr; }
  void reset() noexcept;

 private:
  friend class PreparedGeometryState;
  explicit PreparedIndexLease(std::shared_ptr<PreparedGeometryState> state) noexcept
      : state_(std::move(state)) {}
  std::shared_ptr<PreparedGeometryState> state_;
};

// The state of one prepared geometry object, shared by its handle and by the
// executions that read its geometry, so an execution keeps it after the
// handle's last release. Thread-safe.
class PreparedGeometryState final
    : public std::enable_shared_from_this<PreparedGeometryState> {
 public:
  // Takes one reference to `context`, `geometry` and `source` (null without
  // one). `geometry_version` is the geometry's identity.
  PreparedGeometryState(cugeo_geometry_cudf_context* context, cugeo_geometry_cuda_geometry* geometry,
                        cugeo_geometry_cudf_parquet_source* source, std::string field_name,
                        cugeo_geometry_cudf_identity identity, cugeo_geometry_cudf_identity geometry_version,
                        std::uint64_t rows, std::uint64_t geometry_bytes);
  PreparedGeometryState(PreparedGeometryState const&) = delete;
  PreparedGeometryState& operator=(PreparedGeometryState const&) = delete;
  ~PreparedGeometryState();

  [[nodiscard]] cugeo_geometry_cuda_geometry* geometry() const noexcept { return geometry_; }
  [[nodiscard]] cugeo_geometry_cudf_identity identity() const noexcept { return identity_; }
  [[nodiscard]] cugeo_geometry_cudf_identity geometry_version() const noexcept { return geometry_version_; }
  [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }

  // CUGEO_GEOMETRY_CUDF_IO_ERROR when a file of the source changed since it was opened.
  void check_source() const;

  struct Hit final {
    cugeo_geometry_cuda_index* index{};  // one reference for the caller
    PreparedIndexLease lease;
  };
  // The retained index, retained once more and leased to the caller; no
  // index when none is retained.
  [[nodiscard]] Hit lease_index();
  // Retains `index` (prepared over the whole geometry with one key per row)
  // unless an index is already retained, and leases the retained one to the
  // caller, which keeps its own reference to `index`.
  [[nodiscard]] PreparedIndexLease retain_index(cugeo_geometry_cuda_index* index);
  // Releases the retained index unless leased; its footprint, else 0.
  // Throws, releasing nothing, when the SDK cannot report the footprint.
  std::uint64_t evict_index();
  // Writes `output` whole, or not at all when it throws.
  void info(cugeo_geometry_cudf_prepared_geometry_info& output) const;

 private:
  friend class PreparedIndexLease;
  void end_lease() noexcept;
  // The retained index's footprint at the call, including the overlays
  // region-pair cursors stored on it; 0 without one. Throws when the SDK
  // cannot report it. Requires mutex_.
  [[nodiscard]] std::uint64_t index_bytes() const;

  cugeo_geometry_cudf_context* context_{};
  cugeo_geometry_cuda_geometry* geometry_{};
  cugeo_geometry_cudf_parquet_source* source_{};
  std::string field_name_;
  cugeo_geometry_cudf_identity identity_{};
  cugeo_geometry_cudf_identity geometry_version_{};
  std::uint64_t rows_{};
  std::uint64_t geometry_bytes_{};
  mutable std::mutex mutex_;
  cugeo_geometry_cuda_index* index_{};
  std::uint32_t leases_{};
  std::uint64_t preparations_{};
  std::uint64_t hits_{};
  std::uint64_t evictions_{};
};

// A context's live prepared geometry objects.
class PreparedGeometryRegistry final {
 public:
  void add(std::shared_ptr<PreparedGeometryState> const& state);
  // The live object whose geometry is `geometry` under exactly these
  // identities and row count, or null. Candidate ownership is acquired and
  // released outside the registry lock.
  [[nodiscard]] std::shared_ptr<PreparedGeometryState> find(cugeo_geometry_cuda_geometry* geometry,
                                                            cugeo_geometry_cudf_identity geometry_version,
                                                            cugeo_geometry_cudf_identity owner,
                                                            std::uint64_t rows) const;

 private:
  friend struct PreparedGeometryRegistryTestAccess;
  // Forces a concurrent last-handle release after a weak entry is upgraded.
  void (*after_upgrade_for_test_)(void*){};
  void* test_data_{};
  mutable std::mutex mutex_;
  std::vector<std::weak_ptr<PreparedGeometryState>> states_;
};

}

struct cugeo_geometry_cudf_prepared_geometry final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_prepared_geometry(std::pmr::memory_resource* resource,
                          std::shared_ptr<cugeo::geometry::cudf::detail::PreparedGeometryState> state);

  [[nodiscard]] std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  [[nodiscard]] std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource();
  }
  [[nodiscard]] cugeo::geometry::cudf::detail::PreparedGeometryState& state() const noexcept {
    return *state_;
  }

 private:
  void destroy() noexcept override;
  std::uint64_t creator_pid_{};
  std::shared_ptr<cugeo::geometry::cudf::detail::PreparedGeometryState> state_;
};
