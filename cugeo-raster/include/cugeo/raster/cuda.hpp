// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/memory.hpp>
#include <cugeo/raster/warp.hpp>

namespace cugeo::raster {

namespace cuda {

class layout_copy_execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_layout_cuda_execution,
          cugeo_raster_layout_cuda_execution_query_v1,
          cugeo_raster_layout_cuda_execution_wait_v1,
          cugeo_raster_layout_cuda_execution_destroy_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_layout_cuda_execution,
      cugeo_raster_layout_cuda_execution_query_v1,
      cugeo_raster_layout_cuda_execution_wait_v1,
      cugeo_raster_layout_cuda_execution_destroy_v1>;
  layout_copy_execution() noexcept = default;
  layout_copy_execution(layout_copy_execution &&) noexcept = default;
  layout_copy_execution &operator=(layout_copy_execution &&) noexcept = default;

  cugeo_raster_layout_cuda_receipt_v1 receipt() const {
    cugeo_raster_layout_cuda_receipt_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_layout_cuda_execution_receipt_v1(
                      require_open("CUDA layout-copy execution is closed"),
                      &result, &native_error),
                  native_error, "querying CUDA layout-copy receipt failed");
    return result;
  }

 private:
  explicit layout_copy_execution(cugeo_raster_layout_cuda_execution *handle,
                                 resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
  friend class layout_copy_prepared;
};

class layout_copy_prepared final
    : public detail::retryable_destroy_owner<
          cugeo_raster_layout_cuda_prepared,
          cugeo_raster_layout_cuda_prepared_destroy_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_layout_cuda_prepared,
      cugeo_raster_layout_cuda_prepared_destroy_v1>;
  layout_copy_prepared() noexcept = default;
  layout_copy_prepared(layout_copy_prepared &&) noexcept = default;
  layout_copy_prepared &operator=(layout_copy_prepared &&) noexcept = default;

  static layout_copy_prepared create(
      const cugeo_raster_layout_cuda_options_v1 &options) {
    cugeo_raster_layout_cuda_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_layout_cuda_prepare_v1(&options, &raw, &native_error),
                  native_error, "preparing CUDA layout copy failed");
    return layout_copy_prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared CUDA layout copy"));
  }

  layout_copy_execution enqueue(const cugeo_raster_layout_cuda_io_v1 &io,
                                cuda_stream_ref stream,
                                resource_lease lease = {}) const {
    cugeo_raster_layout_cuda_execution *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_layout_cuda_enqueue_v1(
                      require_open("prepared CUDA layout copy is closed"), &io,
                      stream.native_handle(), &raw, &native_error),
                  native_error, "enqueuing CUDA layout copy failed");
    return layout_copy_execution(
        detail::require_created(
            raw, "cugeo-raster returned a null CUDA layout-copy execution"),
        std::move(lease));
  }

 private:
  explicit layout_copy_prepared(cugeo_raster_layout_cuda_prepared *handle) noexcept
      : owner(handle) {}
};

class bip_allocation final
    : public detail::retryable_destroy_owner<
          cugeo_raster_cuda_bip_allocation,
          cugeo_raster_cuda_bip_allocation_destroy_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_cuda_bip_allocation,
      cugeo_raster_cuda_bip_allocation_destroy_v1>;
  bip_allocation() noexcept = default;
  bip_allocation(bip_allocation &&) noexcept = default;
  bip_allocation &operator=(bip_allocation &&) noexcept = default;

  static bip_allocation create(
      const cugeo_raster_cuda_bip_allocation_options_v1 &options,
      cugeo_raster_cuda_bip_allocation_info_v1 *info = nullptr) {
    cugeo_raster_cuda_bip_allocation_info_v1 local_info{};
    if (info == nullptr) {
      local_info.abi_size = sizeof(local_info);
      info = &local_info;
    }
    cugeo_raster_cuda_bip_allocation *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_cuda_bip_allocation_create_v1(
                      &options, &raw, info, &native_error),
                  native_error, "allocating CUDA pitched BIP storage failed");
    return bip_allocation(detail::require_created(
        raw, "cugeo-raster returned a null CUDA BIP allocation"));
  }

  cugeo_raster_cuda_bip_allocation_info_v1 info() const {
    cugeo_raster_cuda_bip_allocation_info_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_cuda_bip_allocation_get_info_v1(
                      require_open("CUDA BIP allocation is closed"), &result,
                      &native_error),
                  native_error, "querying CUDA BIP allocation failed");
    return result;
  }

  cugeo_raster_raster_v1 raster() const {
    cugeo_raster_raster_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_cuda_bip_allocation_get_raster_v1(
                      require_open("CUDA BIP allocation is closed"), &result,
                      &native_error),
                  native_error, "querying CUDA BIP raster failed");
    return result;
  }

  cugeo_raster_cuda_owner_v1 borrowed_owner() const {
    cugeo_raster_cuda_owner_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_cuda_bip_allocation_get_owner_v1(
                      require_open("CUDA BIP allocation is closed"), &result,
                      &native_error),
                  native_error, "querying CUDA BIP owner failed");
    return result;
  }

 private:
  explicit bip_allocation(cugeo_raster_cuda_bip_allocation *handle) noexcept
      : owner(handle) {}
};

class affine_execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_execution, cugeo_raster_execution_query, cugeo_raster_execution_wait,
          cugeo_raster_execution_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_execution, cugeo_raster_execution_query, cugeo_raster_execution_wait,
      cugeo_raster_execution_close_v1>;
  affine_execution() noexcept = default;
  affine_execution(affine_execution &&) noexcept = default;
  affine_execution &operator=(affine_execution &&) noexcept = default;

  cugeo_raster_compute_receipt_v1 receipt() const {
    cugeo_raster_compute_receipt_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_execution_receipt_v1(
                      require_open("CUDA affine execution is closed"), &result,
                      &native_error),
                  native_error, "querying CUDA affine receipt failed");
    return result;
  }

 private:
  explicit affine_execution(cugeo_raster_execution *handle,
                            resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
  friend class affine_prepared;
};

class affine_prepared final
    : public detail::infallible_owner<cugeo_raster_prepared,
                                      cugeo_raster_prepared_release> {
 public:
  using owner =
      detail::infallible_owner<cugeo_raster_prepared, cugeo_raster_prepared_release>;
  affine_prepared() noexcept = default;
  affine_prepared(affine_prepared &&) noexcept = default;
  affine_prepared &operator=(affine_prepared &&) noexcept = default;

  static affine_prepared create(const affine_warp &plan,
                                cuda_context_ref cuda_context) {
    if (!plan.is_open()) {
      detail::raise(error_code::invalid_argument, "affine warp is closed");
    }
    cugeo_raster_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_prepare_cuda(plan.native_handle(),
                                        cuda_context.native_handle(), &raw,
                                        &native_error),
                  native_error, "preparing CUDA affine warp failed");
    return affine_prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared CUDA affine warp"));
  }

  affine_execution enqueue(const cugeo_raster_warp_io &io,
                           cuda_stream_ref stream,
                           resource_lease lease = {}) const {
    cugeo_raster_execution *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_warp_cuda_enqueue(
                      require_open("prepared CUDA affine warp is closed"), &io,
                      stream.native_handle(), &raw, &native_error),
                  native_error, "enqueuing CUDA affine warp failed");
    return affine_execution(
        detail::require_created(raw,
                                "cugeo-raster returned a null CUDA affine execution"),
        std::move(lease));
  }

 private:
  explicit affine_prepared(cugeo_raster_prepared *handle) noexcept : owner(handle) {}
};

class reproject_execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_reproject_execution, cugeo_raster_reproject_execution_query,
          cugeo_raster_reproject_execution_wait,
          cugeo_raster_reproject_execution_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_reproject_execution, cugeo_raster_reproject_execution_query,
      cugeo_raster_reproject_execution_wait, cugeo_raster_reproject_execution_close_v1>;
  reproject_execution() noexcept = default;
  reproject_execution(reproject_execution &&) noexcept = default;
  reproject_execution &operator=(reproject_execution &&) noexcept = default;

  cugeo_raster_compute_receipt_v1 receipt() const {
    cugeo_raster_compute_receipt_v1 result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_reproject_execution_receipt_v1(
                      require_open("CUDA reproject execution is closed"),
                      &result, &native_error),
                  native_error, "querying CUDA reproject receipt failed");
    return result;
  }

  std::string memory() const {
    return detail::copy_native_string([&](char *buffer,std::size_t capacity,
        std::size_t *required,cugeo_raster_error *failure) {
      return cugeo_raster_reproject_execution_memory(require_open("CUDA reproject execution is closed"),
          buffer,capacity,required,failure);
    },"querying CUDA reproject resources failed");
  }

 private:
  explicit reproject_execution(cugeo_raster_reproject_execution *handle,
                               resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
  friend class reproject_prepared;
};

class reproject_prepared final
    : public detail::infallible_owner<cugeo_raster_reproject_prepared,
                                      cugeo_raster_reproject_prepared_release> {
 public:
  using owner = detail::infallible_owner<
      cugeo_raster_reproject_prepared, cugeo_raster_reproject_prepared_release>;
  reproject_prepared() noexcept = default;
  reproject_prepared(reproject_prepared &&) noexcept = default;
  reproject_prepared &operator=(reproject_prepared &&) noexcept = default;

  static reproject_prepared create(const cugeo_raster_reproject_plan *plan,
                                   cuda_context_ref cuda_context,
                                   std::size_t maximum_pixels) {
    if (plan == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "reproject plan handle is null");
    }
    cugeo_raster_reproject_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_reproject_prepare_cuda(
                      plan, cuda_context.native_handle(), maximum_pixels, &raw,
                      &native_error),
                  native_error, "preparing CUDA reprojection failed");
    return reproject_prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared CUDA reprojection"));
  }

  reproject_execution enqueue(const cugeo_raster_warp_io &io, void *scratch,
                              std::size_t scratch_bytes,
                              cuda_stream_ref stream,
                              resource_lease lease = {}) const {
    cugeo_raster_reproject_execution *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_reproject_cuda_enqueue(
                      require_open("prepared CUDA reprojection is closed"), &io,
                      scratch, scratch_bytes, stream.native_handle(), &raw,
                      &native_error),
                  native_error, "enqueuing CUDA reprojection failed");
    return reproject_execution(
        detail::require_created(
            raw, "cugeo-raster returned a null CUDA reproject execution"),
        std::move(lease));
  }

 private:
  explicit reproject_prepared(cugeo_raster_reproject_prepared *handle) noexcept
      : owner(handle) {}
};

class orthorect_execution;

class orthorect_geometry final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_orthorect_geometry, cugeo_raster_orthorect_geometry_query,
          cugeo_raster_orthorect_geometry_wait,
          cugeo_raster_orthorect_geometry_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_orthorect_geometry, cugeo_raster_orthorect_geometry_query,
      cugeo_raster_orthorect_geometry_wait, cugeo_raster_orthorect_geometry_close_v1>;
  orthorect_geometry() noexcept = default;
  orthorect_geometry(orthorect_geometry &&) noexcept = default;
  orthorect_geometry &operator=(orthorect_geometry &&) noexcept = default;

  cugeo_raster_geometry_result_v1 result() const {
    cugeo_raster_geometry_result_v1 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_orthorect_geometry_result(
                      require_open("CUDA orthorect geometry is closed"),
                      &value, &native_error),
                  native_error, "querying CUDA orthorect geometry failed");
    return value;
  }

  orthorect_execution sample(const cugeo_raster_orthorect_io_v1 &io,
                             cuda_stream_ref stream,
                             resource_lease lease = {}) const;

 private:
  explicit orthorect_geometry(cugeo_raster_orthorect_geometry *handle,
                              resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
  friend class orthorect_prepared;
};

class orthorect_execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_orthorect_execution, cugeo_raster_orthorect_execution_query,
          cugeo_raster_orthorect_execution_wait,
          cugeo_raster_orthorect_execution_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_orthorect_execution, cugeo_raster_orthorect_execution_query,
      cugeo_raster_orthorect_execution_wait,
      cugeo_raster_orthorect_execution_close_v1>;
  orthorect_execution() noexcept = default;
  orthorect_execution(orthorect_execution &&) noexcept = default;
  orthorect_execution &operator=(orthorect_execution &&) noexcept = default;

  cugeo_raster_orthorect_result_v1 result() const {
    cugeo_raster_orthorect_result_v1 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_orthorect_execution_result(
                      require_open("CUDA orthorect execution is closed"),
                      &value, &native_error),
                  native_error, "querying CUDA orthorect result failed");
    return value;
  }

  cugeo_raster_compute_receipt_v1 receipt() const {
    cugeo_raster_compute_receipt_v1 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_orthorect_execution_compute_receipt_v1(
                      require_open("CUDA orthorect execution is closed"),
                      &value, &native_error),
                  native_error, "querying CUDA orthorect receipt failed");
    return value;
  }

 private:
  explicit orthorect_execution(cugeo_raster_orthorect_execution *handle,
                               resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
  friend class orthorect_geometry;
};

inline orthorect_execution orthorect_geometry::sample(
    const cugeo_raster_orthorect_io_v1 &io, cuda_stream_ref stream,
    resource_lease lease) const {
  cugeo_raster_orthorect_execution *raw = nullptr;
  cugeo_raster_error native_error = detail::error_record();
  detail::check(cugeo_raster_orthorect_sample_cuda_enqueue(
                    require_open("CUDA orthorect geometry is closed"), &io,
                    stream.native_handle(), &raw, &native_error),
                native_error, "enqueuing CUDA orthorect sampling failed");
  return orthorect_execution(
      detail::require_created(
          raw, "cugeo-raster returned a null CUDA orthorect execution"),
      std::move(lease));
}

class orthorect_prepared final
    : public detail::infallible_owner<cugeo_raster_orthorect_prepared,
                                      cugeo_raster_orthorect_prepared_release> {
 public:
  using owner = detail::infallible_owner<
      cugeo_raster_orthorect_prepared, cugeo_raster_orthorect_prepared_release>;
  orthorect_prepared() noexcept = default;
  orthorect_prepared(orthorect_prepared &&) noexcept = default;
  orthorect_prepared &operator=(orthorect_prepared &&) noexcept = default;

  static orthorect_prepared create(const cugeo_raster_orthorect_plan *plan,
                                   cuda_context_ref cuda_context,
                                   std::size_t maximum_pixels) {
    if (plan == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "orthorectification plan handle is null");
    }
    cugeo_raster_orthorect_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_orthorect_prepare_cuda(
                      plan, cuda_context.native_handle(), maximum_pixels, &raw,
                      &native_error),
                  native_error, "preparing CUDA orthorectification failed");
    return orthorect_prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared CUDA orthorectification"));
  }

  struct scratch_layout {
    std::size_t bytes;
    std::size_t alignment;
    std::size_t coordinate_workspace_upper_bound;
  };

  scratch_layout scratch(const cugeo_raster_orthorect_tile_v1 &tile) const {
    scratch_layout result{};
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_orthorect_cuda_scratch_bytes(
                      require_open("prepared CUDA orthorectification is closed"),
                      &tile, &result.bytes, &result.alignment,
                      &result.coordinate_workspace_upper_bound, &native_error),
                  native_error, "querying CUDA orthorect scratch failed");
    return result;
  }

  orthorect_geometry enqueue_geometry(
      const cugeo_raster_terrain_io_v1 &terrain,
      const cugeo_raster_orthorect_tile_v1 &tile, void *scratch,
      std::size_t scratch_bytes, std::uint8_t *status,
      std::size_t status_bytes, cuda_stream_ref stream,
      resource_lease lease = {}) const {
    cugeo_raster_orthorect_geometry *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_orthorect_geometry_cuda_enqueue(
                      require_open("prepared CUDA orthorectification is closed"),
                      &terrain, &tile, scratch, scratch_bytes, status,
                      status_bytes, stream.native_handle(), &raw,
                      &native_error),
                  native_error, "enqueuing CUDA orthorect geometry failed");
    return orthorect_geometry(
        detail::require_created(
            raw, "cugeo-raster returned a null CUDA orthorect geometry"),
        std::move(lease));
  }

 private:
  explicit orthorect_prepared(cugeo_raster_orthorect_prepared *handle) noexcept
      : owner(handle) {}
};

class composite_execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_composite_execution, cugeo_raster_composite_execution_query,
          cugeo_raster_composite_execution_wait,
          cugeo_raster_composite_execution_close_v1> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_composite_execution, cugeo_raster_composite_execution_query,
      cugeo_raster_composite_execution_wait, cugeo_raster_composite_execution_close_v1>;
  composite_execution() noexcept = default;
  composite_execution(composite_execution &&) noexcept = default;
  composite_execution &operator=(composite_execution &&) noexcept = default;

  cugeo_raster_composite_compute_receipt_v2 receipt() const {
    cugeo_raster_composite_compute_receipt_v2 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_execution_compute_receipt_v2(
                      require_open("CUDA composite execution is closed"),
                      &value, &native_error),
                  native_error, "querying CUDA composite receipt failed");
    return value;
  }

 private:
  explicit composite_execution(cugeo_raster_composite_execution *handle) noexcept
      : owner(handle) {}
  friend class composite_session;
};

class composite_session final
    : public detail::retryable_destroy_owner<
          cugeo_raster_composite_cuda_session,
          cugeo_raster_composite_cuda_session_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_composite_cuda_session,
      cugeo_raster_composite_cuda_session_close_v1>;
  composite_session() noexcept = default;
  composite_session(composite_session &&) noexcept = default;
  composite_session &operator=(composite_session &&) noexcept = default;

  void accumulate(const cugeo_raster_composite_cuda_candidate_v1 &candidate) {
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_session_accumulate(
                      require_open("CUDA composite session is closed"),
                      &candidate, &native_error),
                  native_error, "accumulating CUDA composite candidate failed");
  }

  void next_pass() {
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_next_pass(
                      require_open("CUDA composite session is closed"),
                      &native_error),
                  native_error, "advancing CUDA composite pass failed");
  }

  void cancel() {
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_cancel(
                      require_open("CUDA composite session is closed"),
                      &native_error),
                  native_error, "cancelling CUDA composite session failed");
  }

  cugeo_raster_composite_cuda_status_v1 status() const {
    cugeo_raster_composite_cuda_status_v1 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_session_status(
                      require_open("CUDA composite session is closed"), &value,
                      &native_error),
                  native_error, "querying CUDA composite status failed");
    return value;
  }

  cugeo_raster_composite_compute_receipt_v2 receipt() const {
    cugeo_raster_composite_compute_receipt_v2 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_session_compute_receipt_v2(
                      require_open("CUDA composite session is closed"), &value,
                      &native_error),
                  native_error, "querying CUDA composite receipt failed");
    return value;
  }

  composite_execution finalize(
      const cugeo_raster_composite_cuda_output_v1 &output) {
    cugeo_raster_composite_execution *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_session_finalize(
                      require_open("CUDA composite session is closed"), &output,
                      &raw, &native_error),
                  native_error, "finalizing CUDA composite session failed");
    return composite_execution(detail::require_created(
        raw, "cugeo-raster returned a null CUDA composite execution"));
  }

 private:
  explicit composite_session(cugeo_raster_composite_cuda_session *handle) noexcept
      : owner(handle) {}
  friend class composite_prepared;
};

class composite_prepared final
    : public detail::retryable_destroy_owner<cugeo_raster_composite_prepared,
                                             cugeo_raster_composite_prepared_close_v1> {
 public:
  using owner = detail::retryable_destroy_owner<
      cugeo_raster_composite_prepared, cugeo_raster_composite_prepared_close_v1>;
  composite_prepared() noexcept = default;
  composite_prepared(composite_prepared &&) noexcept = default;
  composite_prepared &operator=(composite_prepared &&) noexcept = default;

  static composite_prepared create(const cugeo_raster_composite_plan *plan,
                                   cuda_context_ref cuda_context) {
    if (plan == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "composite plan handle is null");
    }
    cugeo_raster_composite_prepared *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_prepare_cuda(
                      plan, cuda_context.native_handle(), &raw, &native_error),
                  native_error, "preparing CUDA composite failed");
    return composite_prepared(detail::require_created(
        raw, "cugeo-raster returned a null prepared CUDA composite"));
  }

  cugeo_raster_composite_cuda_layout_v1 state_layout(
      const cugeo_raster_composite_cuda_tile_v1 &tile) const {
    cugeo_raster_composite_cuda_layout_v1 value{};
    value.abi_size = sizeof(value);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_state_layout(
                      require_open("prepared CUDA composite is closed"), &tile,
                      &value, &native_error),
                  native_error, "querying CUDA composite layout failed");
    return value;
  }

  composite_session begin(const cugeo_raster_composite_cuda_begin_v1 &begin) const {
    cugeo_raster_composite_cuda_session *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_composite_cuda_begin(
                      require_open("prepared CUDA composite is closed"), &begin,
                      &raw, &native_error),
                  native_error, "beginning CUDA composite session failed");
    return composite_session(detail::require_created(
        raw, "cugeo-raster returned a null CUDA composite session"));
  }

 private:
  explicit composite_prepared(cugeo_raster_composite_prepared *handle) noexcept
      : owner(handle) {}
};

/* This deliberately closed operation owns one exact CUDA fusion leaf rather
 * than introducing a generic graph or reducer facade. */
using sample_minimum_spec = cugeo_raster_sample_minimum_spec_v1;
using sample_minimum_io = cugeo_raster_sample_minimum_io_v1;
using sample_minimum_receipt = cugeo_raster_sample_minimum_receipt_v1;

class sample_minimum_execution {
 public:
  sample_minimum_execution(sample_minimum_execution &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        receipt_(other.receipt_),
        lease_(std::move(other.lease_)) {}
  sample_minimum_execution &operator=(sample_minimum_execution &&other) noexcept {
    if (this != &other) {
      cleanup();
      handle_ = std::exchange(other.handle_, nullptr);
      receipt_ = other.receipt_;
      lease_ = std::move(other.lease_);
    }
    return *this;
  }
  sample_minimum_execution(const sample_minimum_execution &) = delete;
  sample_minimum_execution &operator=(const sample_minimum_execution &) = delete;
  ~sample_minimum_execution() noexcept { cleanup(); }

  bool query() {
    std::uint32_t complete = 0;
    receipt_.abi_size = sizeof(receipt_);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sample_minimum_execution_query_v1(
                      require_open(), &complete, &receipt_, &native_error),
                  native_error, "querying sample-minimum failed");
    return complete != 0;
  }

  const sample_minimum_receipt &wait() {
    receipt_.abi_size = sizeof(receipt_);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sample_minimum_execution_wait_v1(
                      require_open(), &receipt_, &native_error),
                  native_error, "waiting for sample-minimum failed");
    return receipt_;
  }

  std::string explain() const {
    const auto *handle = require_open();
    return detail::copy_native_string(
        [handle](char *buffer, std::size_t capacity, std::size_t *required,
                 cugeo_raster_error *native_error) {
          return cugeo_raster_sample_minimum_execution_explain_v1(
              handle, buffer, capacity, required, native_error);
        },
        "querying sample-minimum diagnostics failed");
  }

  const sample_minimum_receipt &receipt() const noexcept { return receipt_; }

  void close() {
    if (handle_ == nullptr) return;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sample_minimum_execution_close_v1(
                      &handle_, &native_error),
                  native_error, "closing sample-minimum failed");
    lease_ = {};
  }

 private:
  friend class sample_minimum_prepared;
  sample_minimum_execution(cugeo_raster_sample_minimum_execution *handle,
                           sample_minimum_receipt receipt,
                           resource_lease lease = {}) noexcept
      : handle_(handle), receipt_(receipt), lease_(std::move(lease)) {}

  cugeo_raster_sample_minimum_execution *require_open() const {
    if (handle_ == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "sample-minimum execution is closed");
    }
    return handle_;
  }

  void cleanup() noexcept {
    if (handle_ != nullptr) {
      cugeo_raster_sample_minimum_execution_release_v1(
          std::exchange(handle_, nullptr));
    }
    lease_ = {};
  }

  cugeo_raster_sample_minimum_execution *handle_ = nullptr;
  sample_minimum_receipt receipt_{};
  resource_lease lease_{};
};

class sample_minimum_prepared {
 public:
  sample_minimum_prepared(sample_minimum_prepared &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  sample_minimum_prepared &operator=(sample_minimum_prepared &&other) noexcept {
    if (this != &other) {
      cleanup();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  sample_minimum_prepared(const sample_minimum_prepared &) = delete;
  sample_minimum_prepared &operator=(const sample_minimum_prepared &) = delete;
  ~sample_minimum_prepared() noexcept { cleanup(); }

  static sample_minimum_prepared create(const sample_minimum_spec &specification,
                                        cuda_context_ref context) {
    cugeo_raster_sample_minimum_prepared *handle = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sample_minimum_prepare_cuda_v1(
                      &specification, context.native_handle(), &handle,
                      &native_error),
                  native_error, "preparing sample-minimum failed");
    return sample_minimum_prepared(detail::require_created(
        handle, "cugeo-raster returned a null sample-minimum prepared owner"));
  }

  sample_minimum_execution enqueue(const sample_minimum_io &io,
                                   cuda_stream_ref stream,
                                   resource_lease lease = {}) const {
    sample_minimum_receipt receipt{};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_sample_minimum_execution *execution = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sample_minimum_enqueue_v1(
                      require_open(), &io, stream.native_handle(), &receipt,
                      &execution, &native_error),
                  native_error, "enqueuing sample-minimum failed");
    return sample_minimum_execution(
        detail::require_created(
            execution, "cugeo-raster returned a null sample-minimum execution"),
        receipt, std::move(lease));
  }

  void close() {
    if (handle_ == nullptr) return;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_sample_minimum_prepared_close_v1(
                      &handle_, &native_error),
                  native_error, "closing sample-minimum prepared owner failed");
  }

 private:
  explicit sample_minimum_prepared(
      cugeo_raster_sample_minimum_prepared *handle) noexcept
      : handle_(handle) {}

  const cugeo_raster_sample_minimum_prepared *require_open() const {
    if (handle_ == nullptr) {
      detail::raise(error_code::invalid_argument,
                    "sample-minimum prepared owner is closed");
    }
    return handle_;
  }

  void cleanup() noexcept {
    if (handle_ != nullptr) {
      cugeo_raster_sample_minimum_prepared_release_v1(
          std::exchange(handle_, nullptr));
    }
  }

  cugeo_raster_sample_minimum_prepared *handle_ = nullptr;
};

static_assert(!std::is_copy_constructible<sample_minimum_prepared>::value,
              "sample-minimum prepared owns its native handle");
static_assert(!std::is_copy_constructible<sample_minimum_execution>::value,
              "sample-minimum execution owns its native handle");
static_assert(std::is_nothrow_destructible<sample_minimum_execution>::value,
              "sample-minimum cleanup must not throw");

}  // namespace cuda

}  // namespace cugeo::raster
