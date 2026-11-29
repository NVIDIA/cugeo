// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/read.hpp>
#include <cugeo/raster/warp.hpp>
#include <cugeo/raster/metadata.hpp>
#include <span>

namespace cugeo::raster {

namespace detail {
using dataset_handle = unique_handle<cugeo_raster_dataset, cugeo_raster_dataset_release_v1>;
struct dataset_state {
  explicit dataset_state(dataset_handle value) noexcept : handle(std::move(value)) {}
  dataset_handle handle;
};
}  // namespace detail

class read_batch_plan;

class mask_cuda_execution final
    : public detail::retryable_destroy_async_owner<
          cugeo_raster_mask_cuda_execution, cugeo_raster_mask_cuda_query,
          cugeo_raster_mask_cuda_wait, cugeo_raster_mask_cuda_close> {
 public:
  using owner = detail::retryable_destroy_async_owner<
      cugeo_raster_mask_cuda_execution, cugeo_raster_mask_cuda_query,
      cugeo_raster_mask_cuda_wait, cugeo_raster_mask_cuda_close>;
  mask_cuda_execution() noexcept = default;
  mask_cuda_execution(mask_cuda_execution &&) noexcept = default;
  mask_cuda_execution &operator=(mask_cuda_execution &&) noexcept = default;

  cugeo_raster_mask_cuda_receipt receipt() const {
    cugeo_raster_mask_cuda_receipt result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_get_receipt(
        require_open("mask execution is closed"), &result, &error), error,
        "querying mask receipt failed");
    return result;
  }

  /// Sample the original map at spec.sampling.destination_origin plus local
  /// output indices. The supplied local output and source owners outlive close.
  static mask_cuda_execution sample(
      const cugeo_raster_mask_sample_spec &spec,
      const cugeo_raster_native_raster_v1 *decoded,
      const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_mask_cuda_options &options, resource_lease lease = {}) {
    cugeo_raster_mask_cuda_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_sample(&spec, decoded, &destination,
        &options, &handle, &error), error, "sampling CUDA masks failed");
    return mask_cuda_execution(handle, std::move(lease));
  }

  static std::size_t primitive_host_bytes() {
    std::size_t bytes = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_primitive_host_bytes(&bytes, &error),
        error, "querying mask host charge failed");
    return bytes;
  }

  static std::size_t finish_host_bytes(
      const cugeo_raster_mask_pixel_finish_spec &spec,
      const cugeo_raster_native_raster_v1 &source,
      const cugeo_raster_native_raster_v1 *masks,
      const cugeo_raster_native_raster_v1 *coverage,
      const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_mask_cuda_options &options) {
    std::size_t bytes = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_finish_host_bytes(&spec, &source, masks,
        coverage, &destination, &options, &bytes, &error), error,
        "querying pixel finishing host charge failed");
    return bytes;
  }

  static mask_cuda_execution finish_pixels(
      const cugeo_raster_mask_pixel_finish_spec &spec,
      const cugeo_raster_native_raster_v1 &source,
      const cugeo_raster_native_raster_v1 *masks,
      const cugeo_raster_native_raster_v1 *coverage,
      const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_mask_cuda_options &options, resource_lease lease = {}) {
    cugeo_raster_mask_cuda_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_finish_pixels(&spec, &source, masks,
        coverage, &destination, &options, &handle, &error), error,
        "finishing ordinary CUDA pixels failed");
    return mask_cuda_execution(handle, std::move(lease));
  }

  static mask_cuda_execution pack(
      const cugeo_raster_native_raster_v1 &source,
      const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_mask_cuda_options &options, resource_lease lease = {}) {
    cugeo_raster_mask_cuda_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_pack(&source, &destination, &options,
        &handle, &error), error, "packing CUDA masks failed");
    return mask_cuda_execution(handle, std::move(lease));
  }

  static mask_cuda_execution any_valid(
      const cugeo_raster_native_raster_v1 &sampled,
      const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_mask_cuda_options &options, resource_lease lease = {}) {
    cugeo_raster_mask_cuda_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_any_valid(&sampled, &destination,
        &options, &handle, &error), error, "combining CUDA masks failed");
    return mask_cuda_execution(handle, std::move(lease));
  }

  void download_packed(const cugeo_raster_memory_resource *pinned_resource, uint8_t *destination,
                       size_t extent, size_t retained_backing, size_t budget) {
    auto e=detail::error_record();
    detail::check(cugeo_raster_mask_cuda_download_packed(require_open("mask execution is closed"), pinned_resource, destination, extent, retained_backing, budget, &e), e, "downloading encoded mask failed");
  }

  std::span<const uint8_t> packed_bytes() {
    const uint8_t *data=nullptr;
    size_t bytes=0;
    auto e=detail::error_record();
    detail::check(cugeo_raster_mask_cuda_packed_bytes(require_open("mask execution is closed"), &data, &bytes, &e), e, "borrowing encoded mask failed");
    return {data, bytes};
  }

  static mask_cuda_execution unpack(
      const cugeo_raster_native_raster_v1 &packed, std::size_t bit_offset,
      std::uint32_t fill_order, const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_mask_cuda_options &options, resource_lease lease = {}) {
    cugeo_raster_mask_cuda_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_cuda_unpack(&packed, bit_offset, fill_order,
        &destination, &options, &handle, &error), error,
        "unpacking CUDA masks failed");
    return mask_cuda_execution(handle, std::move(lease));
  }

 private:
  explicit mask_cuda_execution(cugeo_raster_mask_cuda_execution *handle,
                               resource_lease lease = {}) noexcept
      : owner(handle, std::move(lease)) {}
  friend class dataset;
  friend class mask_plan;
};

class mask_plan final
    : public detail::retryable_destroy_owner<cugeo_raster_mask_plan,
                                             cugeo_raster_mask_plan_close> {
 public:
  using owner = detail::retryable_destroy_owner<cugeo_raster_mask_plan,
                                               cugeo_raster_mask_plan_close>;
  mask_plan(mask_plan &&) noexcept = default;
  mask_plan &operator=(mask_plan &&) noexcept = default;

  cugeo_raster_mask_plan_info info() const {
    cugeo_raster_mask_plan_info result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_plan_info_get(require_open("mask plan is closed"),
        &result, &error), error, "querying native mask plan failed");
    return result;
  }

  std::pair<std::uint64_t, cugeo_raster_mask_sample_spec> sample_spec(
      std::size_t selected_position,
      cugeo_raster_mask_plan_projection projection = CUGEO_RASTER_MASK_PLAN_SOURCE) const {
    std::pair<std::uint64_t, cugeo_raster_mask_sample_spec> result{};
    result.second.abi_size = sizeof(result.second);
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_plan_sample_spec(require_open("mask plan is closed"),
        selected_position, static_cast<std::uint32_t>(projection), &result.first, &result.second, &error), error,
        "querying native mask source failed");
    return result;
  }

  std::uint32_t admit_source(std::size_t selected_position,
      const cugeo_raster_read_batch_cancellation *cancellation = nullptr) const {
    std::uint32_t result{};
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_plan_admit_source(require_open("mask plan is closed"),
        selected_position, cancellation, &result, &error), error, "admitting native mask source failed");
    return result;
  }

  cugeo_raster_mask_storage_requirements storage_requirements(
      std::size_t selected_position, const cugeo_raster_native_raster_v1 &destination,
      std::size_t retained_device_bytes, std::size_t budget) const {
    cugeo_raster_mask_storage_requirements result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_plan_storage_requirements(require_open("mask plan is closed"),
        selected_position, &destination, retained_device_bytes, budget, &result, &error),
        error, "querying native mask storage requirements failed");
    return result;
  }

  mask_cuda_execution enqueue_storage(std::size_t selected_position,
      const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_memory_resource *device,
      const cugeo_raster_memory_resource *pinned,
      const cugeo_raster_mask_cuda_options &options, resource_lease lease = {}) const {
    cugeo_raster_mask_cuda_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_mask_plan_enqueue_storage(require_open("mask plan is closed"),
        selected_position, &destination, device, pinned, &options, &handle, &error),
        error, "enqueuing native mask storage failed");
    return mask_cuda_execution(detail::require_created(handle, "null mask storage execution"),
                               std::move(lease));
  }

 private:
  explicit mask_plan(cugeo_raster_mask_plan *handle) : owner(handle) {}
  friend class dataset;
};

class dataset {
 public:
  static dataset open(const std::string &path) { return open_impl(path, 0, false); }

  static dataset open_cached(const std::string &path,
                             std::size_t cache_capacity_bytes) {
    return open_impl(path, cache_capacity_bytes, true);
  }

  static dataset open_bounded(const std::string &path, std::size_t budget_bytes,
                              std::size_t retained_input_bytes = 0) {
    if (budget_bytes == 0) {
      detail::raise(error_code::invalid_argument, "source cap must be positive");
    }
    return open_impl(path, 0, false, budget_bytes, retained_input_bytes);
  }

  cugeo_raster_file_source file_source() const {
    return {sizeof(cugeo_raster_file_source), CUGEO_RASTER_FILE_SOURCE_TIFF, require_open()};
  }

  /// Primary-image scalar facts; flags select nodata and transform inspection.
  cugeo_raster_file_source_facts file_facts(std::uint32_t flags = 0,
      std::size_t budget_bytes = 0, std::size_t retained_input_bytes = 0,
      char *crs = nullptr, std::size_t capacity = 0) const {
    cugeo_raster_file_source_facts result{};
    result.abi_size = sizeof(result);
    result.flags = flags;
    result.budget_bytes = budget_bytes;
    result.retained_input_bytes = retained_input_bytes;
    auto error = detail::error_record();
    const auto source = file_source();
    detail::check(cugeo_raster_file_source_get_facts(&source, &result, crs, capacity, &error),
                  error, "reading file source facts failed");
    return result;
  }

  std::string memory_info_json() const {
    return copy_string(cugeo_raster_dataset_memory_info, "reading source memory facts failed");
  }

  dataset(dataset &&) noexcept = default;
  dataset &operator=(dataset &&) noexcept = default;
  dataset(const dataset &) = delete;
  dataset &operator=(const dataset &) = delete;
  ~dataset() noexcept = default;

  void close() noexcept { state_.reset(); }
  bool is_open() const noexcept { return state_ && state_->handle; }

  cugeo_raster_dataset *native_handle() noexcept {
    return is_open() ? state_->handle.get() : nullptr;
  }
  const cugeo_raster_dataset *native_handle() const noexcept {
    return is_open() ? state_->handle.get() : nullptr;
  }

  point_sample_execution sample(
      const cugeo_raster_point_sample_io_v1 &io,
      std::span<const std::uint32_t> indexes = {}, resource_lease lease = {}) const {
    return point_sample_execution::submit(require_open(), nullptr, io, indexes,
                                           std::move(lease));
  }

  dataset_info info() const {
    dataset_info result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_dataset_get_info_v1(require_open(), &result,
                                                &native_error),
                  native_error, "querying dataset info failed");
    return result;
  }

  image_info image(std::uint64_t image_index) const {
    image_info result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_dataset_get_image_info_v1(
                      require_open(), image_index, &result, &native_error),
                  native_error, "querying image info failed");
    return result;
  }

  georeference georeference_info() const {
    georeference result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_dataset_get_georeference_v1(require_open(), &result,
                                                        &native_error),
                  native_error, "querying georeference failed");
    return result;
  }

  std::string path() const {
    return copy_string(cugeo_raster_dataset_get_path_v1,
                       "querying dataset path failed");
  }

  /// Copied raw CRS citation; empty when absent, never interpreted as WKT.
  std::string crs_text() const {
    return copy_string(cugeo_raster_dataset_get_crs_text_v1,
                       "querying CRS text failed");
  }

  /// Copied complete WKT2_2019; empty when absent, typed error when unsupported.
  std::string crs_definition() const {
    return copy_string(cugeo_raster_dataset_get_crs_definition_v1,
                       "querying canonical CRS definition failed");
  }

  std::string geo_ascii() const {
    return copy_string(cugeo_raster_dataset_get_geo_ascii_v1,
                       "querying GeoTIFF ASCII parameters failed");
  }

  std::vector<std::uint16_t> geo_keys() const {
    return copy_array<std::uint16_t>(cugeo_raster_dataset_get_geo_keys_v1,
                                     "querying GeoTIFF keys failed");
  }

  std::vector<double> geo_doubles() const {
    return copy_array<double>(cugeo_raster_dataset_get_geo_doubles_v1,
                              "querying GeoTIFF doubles failed");
  }

  // Stored tag transport; text-only RPC remains in the metadata catalog.
  std::vector<double> rpc_coefficients() const {
    return copy_array<double>(cugeo_raster_dataset_get_rpc_coefficients_v1,
                              "querying RPC coefficients failed");
  }

  std::vector<band_info> bands(std::uint64_t image_index) const {
    return copy_image_array<band_info>(cugeo_raster_dataset_get_band_info_v1,
                                       image_index,
                                       "querying band metadata failed");
  }

  metadata_catalog metadata(std::uint64_t image_index = 0) const {
    cugeo_raster_metadata *raw = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_dataset_get_metadata_v1(require_open(), image_index, &raw, &error),
                  error, "querying dataset metadata failed");
    return detail::copy_metadata(raw);
  }

  std::vector<std::uint64_t> overview_indices(
      std::uint64_t image_index) const {
    return copy_image_scalar_array(cugeo_raster_dataset_get_overview_indices_v1,
                                   image_index,
                                   "querying overview indices failed");
  }

  std::vector<std::uint64_t> sub_ifd_offsets(
      std::uint64_t image_index) const {
    return copy_image_scalar_array(cugeo_raster_dataset_get_sub_ifd_offsets_v1,
                                   image_index,
                                   "querying SubIFD offsets failed");
  }

  template <typename T>
  read_plan plan_read(std::uint64_t image_index,
                      const window &requested_window,
                      const raster_view<T> &destination) const {
    static_assert(!std::is_const<T>::value,
                  "dataset read destinations must be mutable");
    const cugeo_raster_native_raster_v1 native_destination =
        destination.native_read_view();
    read_plan result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_dataset_plan_read_v1(
                      require_open(), image_index, &requested_window.native(),
                      &native_destination, &result, &native_error),
                  native_error, "planning dataset read failed");
    return result;
  }

  template <typename T>
  void read_into(std::uint64_t image_index, const window &requested_window,
                 const raster_view<T> &destination) const {
    static_assert(!std::is_const<T>::value,
                  "dataset read destinations must be mutable");
    const cugeo_raster_native_raster_v1 native_destination =
        destination.native_read_view();
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_dataset_read_host_v1(
                      require_open(), image_index, &requested_window.native(),
                      &native_destination, &native_error),
                  native_error, "reading dataset window failed");
  }

  mask_plan prepare_mask_plan(std::uint64_t image_index,
      const read_geometry_request &geometry, std::size_t memory_budget_bytes,
      const std::vector<std::uint32_t> &indexes = {}, bool dataset_mask = false,
      const cugeo_raster_read_batch_cancellation *cancellation = nullptr) const {
    cugeo_raster_mask_plan *result = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_dataset_prepare_mask_plan(require_open(), image_index,
        &geometry, static_cast<std::uint32_t>(interpolation::nearest),
        indexes.empty() ? nullptr : indexes.data(), indexes.size(), dataset_mask ? 1u : 0u,
        cancellation, memory_budget_bytes, &result, &error), error, "preparing native mask plan failed");
    return mask_plan(detail::require_created(result, "null native mask plan"));
  }

  mask_cuda_execution read_masks_cuda(
      std::uint64_t image_index, const read_geometry_request &geometry,
      const std::vector<std::uint32_t> &indexes,
      const cugeo_raster_native_raster_v1 &destination,
      const cugeo_raster_mask_cuda_options &options, bool dataset_mask = false,
      resource_lease lease = {}) const {
    cugeo_raster_mask_cuda_execution *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_dataset_read_masks_cuda(require_open(), image_index,
        &geometry, static_cast<std::uint32_t>(interpolation::nearest),
        indexes.empty() ? nullptr : indexes.data(), indexes.size(),
        dataset_mask ? 1U : 0U, nullptr, &destination, &options, &handle, &error), error,
        "reading CUDA masks failed");
    return mask_cuda_execution(handle, std::move(lease));
  }

  cugeo_raster_mask_source mask_source(std::uint64_t image_index,
                                      std::uint64_t band_index) const {
    cugeo_raster_mask_source result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_dataset_mask_source(require_open(), image_index,
                      band_index, &result, &error), error, "inspecting mask source failed");
    return result;
  }

  void read_masks_into(std::uint64_t image_index, const read_geometry_request &geometry,
                       const std::vector<std::uint32_t> &indexes,
                       const raster_view<std::uint8_t> &destination,
                       const read_policy &policy = {}, bool dataset_mask = false) const {
    auto native_destination = destination.native_read_view();
    auto native_policy = policy.native();
    auto error = detail::error_record();
    detail::check(cugeo_raster_dataset_read_masks_host(require_open(), image_index,
                      &geometry, static_cast<std::uint32_t>(interpolation::nearest),
                      indexes.empty() ? nullptr : indexes.data(), indexes.size(),
                      dataset_mask ? 1U : 0U, &native_destination, &native_policy, nullptr, &error),
                  error, "reading dataset masks failed");
  }

  void dataset_mask_into(std::uint64_t image_index, const read_geometry_request &geometry,
                         const raster_view<std::uint8_t> &destination,
                         const read_policy &policy = {}) const {
    read_masks_into(image_index, geometry, {}, destination, policy, true);
  }

  /// Synchronous six-type host read; sampling rounds in the source type before
  /// saturating storage conversion. Explicit fill converts to T; source masks
  /// remain independent. Destination strides and ownership are retained.
  template <typename T>
  cugeo_raster_scalar_read_receipt read_window_into(
      std::uint64_t image_index, const read_geometry_request &geometry,
      interpolation method, const std::vector<std::uint32_t> &indexes,
      const raster_view<T> &destination, const read_policy &policy = {},
      const read_cancellation *cancellation = nullptr) const {
    static_assert(!std::is_const<T>::value,
                  "dataset read destinations must be mutable");
    auto native_destination = destination.native_read_view();
    auto native_policy = policy.native();
    cugeo_raster_scalar_read_receipt result{};
    result.abi_size = sizeof(result);
    auto error = detail::error_record();
    detail::check(cugeo_raster_dataset_read_window_host(
                      require_open(), image_index, &geometry,
                      static_cast<std::uint32_t>(method),
                      indexes.empty() ? nullptr : indexes.data(), indexes.size(),
                      &native_destination, &native_policy,
                      cancellation ? cancellation->native() : nullptr,
                      &result, &error),
                  error, "sampling dataset window failed");
    return result;
  }

  template <typename T>
  std::string read_unsupported_reason(
      std::uint64_t image_index, const window &requested_window,
      const raster_view<T> &destination) const {
    static_assert(!std::is_const<T>::value,
                  "dataset read destinations must be mutable");
    const cugeo_raster_native_raster_v1 native_destination =
        destination.native_read_view();
    auto query = [&](char *buffer, std::size_t capacity,
                     std::size_t *required,
                     cugeo_raster_error *native_error) {
      return cugeo_raster_dataset_get_read_unsupported_reason_v1(
          require_open(), image_index, &requested_window.native(),
          &native_destination, buffer, capacity, required, native_error);
    };
    std::size_t required = 0;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(query(nullptr, 0, &required, &native_error), native_error,
                  "querying read unsupported reason failed");
    if (required == 0) {
      return {};
    }
    std::vector<char> buffer(required);
    native_error = detail::error_record();
    detail::check(query(buffer.data(), buffer.size(), &required, &native_error),
                  native_error, "querying read unsupported reason failed");
    if (required == 0 || required > buffer.size() ||
        buffer[required - 1] != '\0') {
      detail::raise(error_code::internal_error,
                    "cugeo-raster returned an invalid reason extent");
    }
    return std::string(buffer.data(), required - 1);
  }

  read_batch_plan plan_reads(const std::vector<read_request_spec> &specifications,
                             const read_policy &policy = {}) const;

  read_batch_plan plan_reads(const read_request_spec *specifications,
                             std::uint64_t specification_count,
                             const read_policy &policy = {}) const;

 private:
  using string_function = cugeo_raster_error_code(CUGEO_RASTER_CALL *)(
      const cugeo_raster_dataset *, char *, std::size_t, std::size_t *,
      cugeo_raster_error *);

  explicit dataset(std::shared_ptr<detail::dataset_state> state) noexcept
      : state_(std::move(state)) {}

  static dataset open_impl(const std::string &path, std::size_t cache_capacity,
                           bool cached, std::size_t budget_bytes = 0,
                           std::size_t retained_input_bytes = 0) {
    if (path.empty() || std::memchr(path.data(), '\0', path.size()) != nullptr) {
      detail::raise(error_code::invalid_argument,
                    "dataset path must be non-empty and contain no NUL");
    }
    cugeo_raster_dataset *raw = nullptr;
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code = budget_bytes != 0
                                         ? cugeo_raster_dataset_open_bounded(
                                               path.c_str(), budget_bytes, retained_input_bytes,
                                               &raw, &native_error)
                                         : cached
                                         ? cugeo_raster_dataset_open_cached_v1(
                                               path.c_str(), cache_capacity,
                                               &raw, &native_error)
                                         : cugeo_raster_dataset_open_v1(
                                               path.c_str(), &raw, &native_error);
    detail::dataset_handle owned(raw);
    detail::check(code, native_error, "opening dataset failed");
    if (!owned) {
      detail::raise(error_code::internal_error,
                    "cugeo-raster returned a null dataset");
    }
    return dataset(std::make_shared<detail::dataset_state>(std::move(owned)));
  }

  const cugeo_raster_dataset *require_open() const {
    if (!is_open()) {
      detail::raise(error_code::invalid_argument, "dataset is closed");
    }
    return state_->handle.get();
  }

  std::string copy_string(string_function function, const char *operation) const {
    return detail::copy_native_string(
        [&](char *buffer, std::size_t capacity, std::size_t *required,
            cugeo_raster_error *error) {
          return function(require_open(), buffer, capacity, required, error);
        }, operation);
  }

  template <typename T, typename Function>
  std::vector<T> copy_array(Function function, const char *operation) const {
    std::size_t required = 0;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(function(require_open(), nullptr, 0, &required,
                           &native_error),
                  native_error, operation);
    std::vector<T> result(required);
    native_error = detail::error_record();
    detail::check(function(require_open(), result.data(), result.size(),
                           &required, &native_error),
                  native_error, operation);
    if (required != result.size()) {
      detail::raise(error_code::internal_error,
                    "cugeo-raster array extent changed during copy-out");
    }
    return result;
  }

  template <typename T, typename Function>
  std::vector<T> copy_image_array(Function function, std::uint64_t image_index,
                                  const char *operation) const {
    std::size_t required = 0;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(function(require_open(), image_index, nullptr, 0, &required,
                           &native_error),
                  native_error, operation);
    std::vector<T> result(required);
    for (T &value : result) {
      value.abi_size = sizeof(T);
    }
    native_error = detail::error_record();
    detail::check(function(require_open(), image_index, result.data(),
                           result.size(), &required, &native_error),
                  native_error, operation);
    if (required != result.size()) {
      detail::raise(error_code::internal_error,
                    "cugeo-raster metadata extent changed during copy-out");
    }
    return result;
  }

  template <typename Function>
  std::vector<std::uint64_t> copy_image_scalar_array(
      Function function, std::uint64_t image_index,
      const char *operation) const {
    std::size_t required = 0;
    cugeo_raster_error native_error = detail::error_record();
    detail::check(function(require_open(), image_index, nullptr, 0, &required,
                           &native_error),
                  native_error, operation);
    std::vector<std::uint64_t> result(required);
    native_error = detail::error_record();
    detail::check(function(require_open(), image_index, result.data(),
                           result.size(), &required, &native_error),
                  native_error, operation);
    if (required != result.size()) {
      detail::raise(error_code::internal_error,
                    "cugeo-raster metadata extent changed during copy-out");
    }
    return result;
  }

  std::shared_ptr<detail::dataset_state> state_;
  friend class read_batch_plan;
};

class read_batch_plan {
 public:
  read_batch_plan(read_batch_plan &&) noexcept = default;
  read_batch_plan &operator=(read_batch_plan &&other) noexcept {
    if (this != &other) {
      close();
      dataset_ = std::move(other.dataset_);
      handle_ = std::move(other.handle_);
    }
    return *this;
  }
  read_batch_plan(const read_batch_plan &) = delete;
  read_batch_plan &operator=(const read_batch_plan &) = delete;
  ~read_batch_plan() noexcept = default;

  void close() noexcept {
    handle_.reset();
    dataset_.reset();
  }
  bool is_open() const noexcept { return handle_ != nullptr; }

  read_batch_plan_info info() const {
    read_batch_plan_info result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_read_batch_plan_get_info_v1(require_open(), &result,
                                                        &native_error),
                  native_error, "querying read batch plan failed");
    return result;
  }

  read_worker_decision worker_decision() const {
    read_worker_decision result{};
    result.abi_size = sizeof(result);
    cugeo_raster_error native_error = detail::error_record();
    detail::check(cugeo_raster_read_batch_plan_worker_decision_v1(
                      require_open(), &result, &native_error),
                  native_error, "querying read batch worker decision failed");
    return result;
  }

  void read_many_into(const read_request *requests, std::uint64_t request_count,
                      read_result *results, std::uint64_t result_capacity,
                      read_batch_receipt &receipt,
                      const read_cancellation *cancellation = nullptr) const {
    receipt = {};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code = cugeo_raster_dataset_read_many_v1(
        require_dataset(), require_open(), requests, request_count, results,
        result_capacity,
        cancellation == nullptr ? nullptr : cancellation->native(), &receipt,
        &native_error);
    detail::check(code, native_error, "executing read batch failed");
  }

  read_batch_outcome read_many(
      const std::vector<read_request> &requests,
      const read_cancellation *cancellation = nullptr) const {
    read_batch_outcome outcome;
    outcome.receipt.abi_size = sizeof(outcome.receipt);
    outcome.results.resize(requests.size());
    for (read_result &result : outcome.results) {
      result.abi_size = sizeof(result);
    }
    const std::size_t request_count = requests.size();
    cugeo_raster_error native_error = detail::error_record();
    const cugeo_raster_error_code code = cugeo_raster_dataset_read_many_v1(
        require_dataset(), require_open(), requests.data(),
        detail::to_u64(request_count), outcome.results.data(),
        detail::to_u64(outcome.results.size()),
        cancellation == nullptr ? nullptr : cancellation->native(),
        &outcome.receipt, &native_error);
    if (code != CUGEO_RASTER_SUCCESS) {
      throw read_batch_error(
          static_cast<error_code>(static_cast<std::uint32_t>(code)),
          detail::error_message(native_error, "executing read batch failed"),
          std::move(outcome));
    }
    return outcome;
  }

  cugeo_raster_read_batch_plan *native_handle() noexcept { return handle_.get(); }
  const cugeo_raster_read_batch_plan *native_handle() const noexcept {
    return handle_.get();
  }

 private:
  using handle_type = detail::unique_handle<cugeo_raster_read_batch_plan,
                                            cugeo_raster_read_batch_plan_release_v1>;

  read_batch_plan(std::shared_ptr<detail::dataset_state> dataset,
                  handle_type handle) noexcept
      : dataset_(std::move(dataset)), handle_(std::move(handle)) {}

  const cugeo_raster_read_batch_plan *require_open() const {
    if (!handle_) {
      detail::raise(error_code::invalid_argument, "read batch plan is closed");
    }
    return handle_.get();
  }

  const cugeo_raster_dataset *require_dataset() const {
    if (!dataset_ || !dataset_->handle) {
      detail::raise(error_code::invalid_argument,
                    "read batch plan has no dataset");
    }
    return dataset_->handle.get();
  }

  std::shared_ptr<detail::dataset_state> dataset_;
  handle_type handle_;
  friend class dataset;
};

inline read_batch_plan dataset::plan_reads(
    const std::vector<read_request_spec> &specifications,
    const read_policy &policy) const {
  return plan_reads(specifications.data(),
                    detail::to_u64(specifications.size()), policy);
}

inline read_batch_plan dataset::plan_reads(
    const read_request_spec *specifications,
    std::uint64_t specification_count, const read_policy &policy) const {
  const cugeo_raster_read_policy_v1 native_policy = policy.native();
  cugeo_raster_read_batch_plan *raw = nullptr;
  cugeo_raster_error native_error = detail::error_record();
  const cugeo_raster_error_code code = cugeo_raster_dataset_plan_reads_v1(
      require_open(), specifications, specification_count, &native_policy, &raw,
      &native_error);
  read_batch_plan::handle_type owned(raw);
  detail::check(code, native_error, "planning read batch failed");
  if (!owned) {
    detail::raise(error_code::internal_error,
                  "cugeo-raster returned a null read batch plan");
  }
  return read_batch_plan(state_, std::move(owned));
}

static_assert(!std::is_copy_constructible<dataset>::value,
              "dataset owns its native handle");
static_assert(std::is_nothrow_move_constructible<dataset>::value,
              "dataset moves must not throw");
static_assert(std::is_nothrow_destructible<dataset>::value,
              "dataset cleanup must not throw");
static_assert(!std::is_copy_constructible<read_batch_plan>::value,
              "read batch plan owns its native handle");
static_assert(std::is_nothrow_destructible<read_batch_plan>::value,
              "read batch plan cleanup must not throw");

}  // namespace cugeo::raster
