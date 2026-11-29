// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/detail/core.hpp>

namespace cugeo::raster {

namespace composite {

class host_session final
    : public detail::infallible_owner<
          cugeo_raster_composite_host_session,
          cugeo_raster_composite_host_session_release> {
 public:
  using owner = detail::infallible_owner<
      cugeo_raster_composite_host_session,
      cugeo_raster_composite_host_session_release>;
  host_session() noexcept = default;
  host_session(host_session &&) noexcept = default;
  host_session &operator=(host_session &&) noexcept = default;

  static host_session begin(const cugeo_raster_composite_plan *plan,
                            const cugeo_raster_composite_tile_v1 &tile,
                            void *workspace, std::size_t workspace_bytes) {
    if (plan == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "composite plan handle is null");
    }
    cugeo_raster_composite_host_session *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_host_begin(
                      plan, &tile, workspace, workspace_bytes, &raw,
                      &native_error),
                  native_error, "beginning host composite session failed");
    return host_session(detail::require_created(
        raw, "cugeo-raster returned a null host composite session"));
  }

  void accumulate(const cugeo_raster_candidate_v1 &candidate) {
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_host_accumulate(
                      require_open("host composite session is closed"),
                      &candidate, &native_error),
                  native_error, "accumulating host composite candidate failed");
  }

  void next_pass() {
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_host_next_pass(
                      require_open("host composite session is closed"),
                      &native_error),
                  native_error, "advancing host composite pass failed");
  }

  void finalize(const cugeo_raster_composite_output_v1 &output) {
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_host_finalize(
                      require_open("host composite session is closed"), &output,
                      &native_error),
                  native_error, "finalizing host composite session failed");
  }

  cugeo_raster_composite_compute_receipt_v2 receipt() const {
    cugeo_raster_composite_compute_receipt_v2 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_host_compute_receipt_v2(
                      require_open("host composite session is closed"), &value,
                      &native_error),
                  native_error, "querying host composite receipt failed");
    return value;
  }

 private:
  explicit host_session(cugeo_raster_composite_host_session *handle) noexcept
      : owner(handle) {}
};

}  // namespace composite

}  // namespace cugeo::raster
