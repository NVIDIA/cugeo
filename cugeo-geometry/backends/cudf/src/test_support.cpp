// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../tests/test_support.h"

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "program_records.hpp"
#include "table_validation.hpp"
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_TEST_SUPPORT)
#include "cuda_failure.hpp"
#include "native_context_state.hpp"
#include "native_arrow_export.hpp"
#include "execution_binding.hpp"
#include "result_plan.hpp"
#include "native_ops.hpp"
#include "native_result_state.hpp"
#include "literal_materialization_kernels.hpp"
#include "result_handle.hpp"
#include "result_export.hpp"
#include "runtime_bridge.hpp"
#include "pinned_host_fallback.hpp"
#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "table_records.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/interop.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>
#include <rmm/detail/error.hpp>

#include <string>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <memory_resource>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_table_validate(
    cugeo_geometry_cudf_table_desc const* descriptor, cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (descriptor == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null table descriptor");
    }
    (void)validate_table_preflight(*descriptor, std::pmr::get_default_resource());
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_provider_spatial_table_validate(
    cugeo_geometry_cudf_provider_spatial_table_desc const* descriptor,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (descriptor == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "null provider spatial table descriptor");
    }
    (void)validate_provider_spatial_table_preflight(
        *descriptor, std::pmr::get_default_resource());
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_program_compile_report(
    cugeo_geometry_cudf_program_desc const* descriptor,
    cugeo_geometry_cudf_digest256 const* test_backend_digest,
    cugeo_geometry_cudf_program_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null program info output");
  }
  clear_payload_preserve_header(output);
  return boundary(diagnostic, [&] {
    require_output_header(*output, "program info output ABI");
    if (descriptor == nullptr || test_backend_digest == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null test compile input");
    }
    auto* resource = std::pmr::get_default_resource();
    cugeo_geometry_cudf_context* context = create_test_context(*test_backend_digest, resource);
    try {
      auto preflight = validate_program(*context, *descriptor, resource);
      cugeo_geometry_cudf_program* program = copy_program(context, *descriptor, preflight, resource);
      *output = program->info();
      program->release();
    } catch (...) {
      context->release();
      throw;
    }
    context->release();
  });
}

#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_TEST_SUPPORT)
namespace {
std::atomic<bool> consumer_pop_failure_armed{false};

class ConsumerContextScope final {
 public:
  explicit ConsumerContextScope(CUstream stream) {
    if (stream == nullptr || cuStreamGetCtx(stream, &expected_) != CUDA_SUCCESS ||
        expected_ == nullptr || cuCtxPushCurrent(expected_) != CUDA_SUCCESS) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "libcudf Arrow consumer context");
    }
    active_ = true;
  }

  ConsumerContextScope(ConsumerContextScope const&) = delete;
  ConsumerContextScope& operator=(ConsumerContextScope const&) = delete;

  ~ConsumerContextScope() {
    if (!active_) return;
    CUcontext ignored{};
    (void)cuCtxPopCurrent(&ignored);
  }

  void finish() {
    auto const injected = consumer_pop_failure_armed.exchange(false);
    CUcontext popped{};
    if (!active_ || cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
        popped != expected_ || injected) {
      active_ = false;
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "libcudf Arrow consumer context retirement");
    }
    active_ = false;
  }

 private:
  CUcontext expected_{};
  bool active_{};
};

bool zero_words(std::uint64_t const (&values)[4]) noexcept {
  return std::all_of(std::begin(values), std::end(values),
                     [](auto value) { return value == 0; });
}

std::size_t test_type_width(std::uint32_t logical_type) {
  switch (logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return 1;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return 4;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return 8;
    default:
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "libcudf Arrow consumer logical type");
  }
}

::cudf::type_id test_cudf_type(std::uint32_t logical_type) {
  switch (logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return ::cudf::type_id::BOOL8;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return ::cudf::type_id::INT32;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: return ::cudf::type_id::INT64;
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return ::cudf::type_id::FLOAT64;
    default:
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "libcudf Arrow consumer logical type");
  }
}

}

struct cugeo_geometry_cudf_test_current_resource_observer final {
  using AnyResource =
      ::cuda::mr::any_resource<::cuda::mr::device_accessible>;

  cugeo_geometry_cudf_test_current_resource_observer(std::pmr::memory_resource* resource,
                                       CUstream stream)
      : resource_(resource),
        stream_(reinterpret_cast<cudaStream_t>(stream)),
        observer_(AnyResource{rmm::mr::cuda_memory_resource{}}),
        observer_ref_(observer_),
        previous_(rmm::mr::set_current_device_resource(
            AnyResource{observer_})) {
    try {
      sentinel_ = observer_ref_.allocate(
          ::cuda::stream_ref{stream_},
          CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES, 256);
      cugeo::geometry::cudf::detail::require_cuda(
          cudaMemsetAsync(sentinel_, 0x5a, CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES, stream_),
          "current-resource sentinel initialization");
      cugeo::geometry::cudf::detail::require_cuda(cudaStreamSynchronize(stream_),
                                         "current-resource sentinel initialization");
    } catch (...) {
      if (sentinel_ != nullptr) {
        try {
          observer_ref_.deallocate(
              ::cuda::stream_ref{stream_}, sentinel_, sentinel_copy_.size(), 256);
          sentinel_ = nullptr;
          (void)cudaStreamSynchronize(stream_);
        } catch (...) {
          // The constructor must still restore the process-current resource.
        }
      }
      (void)restore_current_noexcept();
      throw;
    }
  }

  cugeo_geometry_cudf_test_current_resource_observer(
      cugeo_geometry_cudf_test_current_resource_observer const&) = delete;
  cugeo_geometry_cudf_test_current_resource_observer& operator=(
      cugeo_geometry_cudf_test_current_resource_observer const&) = delete;

  ~cugeo_geometry_cudf_test_current_resource_observer() {
    if (active_) (void)finish();
  }

  [[nodiscard]] std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource_;
  }

  [[nodiscard]] CUstream driver_stream() const noexcept {
    return reinterpret_cast<CUstream>(stream_);
  }

  [[nodiscard]] bool snapshot(
      cugeo_geometry_cudf_test_current_resource_telemetry* output) const noexcept {
    if (!active_ || output == nullptr ||
        rmm::mr::get_current_device_resource_ref() != observer_ref_) {
      return false;
    }
    fill(output);
    return true;
  }

  [[nodiscard]] bool finish() noexcept {
    if (!active_) return false;
    bool clean = true;
    auto const bytes_before = observer_.get_bytes_counter();
    auto const allocations_before = observer_.get_allocations_counter();
    // libcudf temporaries may have passed through (the backend never
    // displaces this resource), but none may be left live.
    clean = clean && bytes_before.value ==
                         CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES &&
            allocations_before.value == 1;
    if (sentinel_ != nullptr) {
      auto const copy_status =
          cudaMemcpyAsync(sentinel_copy_.data(), sentinel_,
                          sentinel_copy_.size(), cudaMemcpyDeviceToHost, stream_);
      auto const copy_sync_status = cudaStreamSynchronize(stream_);
      auto const contents_valid =
          std::all_of(sentinel_copy_.begin(), sentinel_copy_.end(),
                      [](auto value) { return value == 0x5a; });
      clean = copy_status == cudaSuccess && copy_sync_status == cudaSuccess &&
              contents_valid && clean;
      observer_ref_.deallocate(
          ::cuda::stream_ref{stream_}, sentinel_, sentinel_copy_.size(), 256);
      sentinel_ = nullptr;
      auto const retirement_status = cudaStreamSynchronize(stream_);
      clean = retirement_status == cudaSuccess && clean;
    }
    clean = restore_current_noexcept() && clean;
    auto const bytes_after = observer_.get_bytes_counter();
    auto const allocations_after = observer_.get_allocations_counter();
    return clean && bytes_after.value == 0 && allocations_after.value == 0;
  }

  void fill(cugeo_geometry_cudf_test_current_resource_telemetry* output) const noexcept {
    auto const bytes = observer_.get_bytes_counter();
    auto const allocations = observer_.get_allocations_counter();
    output->live_bytes = static_cast<std::uint64_t>(bytes.value);
    output->peak_bytes = static_cast<std::uint64_t>(bytes.peak);
    output->total_bytes = static_cast<std::uint64_t>(bytes.total);
    output->live_allocations =
        static_cast<std::uint64_t>(allocations.value);
    output->peak_allocations =
        static_cast<std::uint64_t>(allocations.peak);
    output->total_allocations =
        static_cast<std::uint64_t>(allocations.total);
    output->sentinel_bytes = CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES;
  }

 private:
  [[nodiscard]] bool restore_current_noexcept() noexcept {
    if (!active_) return false;
    try {
      auto removed =
          rmm::mr::set_current_device_resource(std::move(previous_));
      active_ = false;
      return rmm::device_async_resource_ref{removed} == observer_ref_;
    } catch (...) {
      return false;
    }
  }

  std::pmr::memory_resource* resource_{};
  cudaStream_t stream_{};
  rmm::mr::statistics_resource_adaptor observer_;
  rmm::device_async_resource_ref observer_ref_;
  AnyResource previous_;
  void* sentinel_{};
  std::array<unsigned char,
             CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES> sentinel_copy_{};
  bool active_{true};
};

namespace {

void prepare_current_resource_output(
    cugeo_geometry_cudf_test_current_resource_telemetry* output) {
  if (output == nullptr) {
    throw cugeo::geometry::cudf::detail::StatusError(
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "current-resource telemetry output");
  }
  cugeo::geometry::cudf::detail::require_output_header(
      *output, "current-resource telemetry ABI");
  cugeo::geometry::cudf::detail::clear_payload_preserve_header(output);
}

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_cudf_consume_arrow_device(
    ArrowSchema const* schema, ArrowDeviceArray const* array,
    std::uint64_t consumer_stream, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (schema == nullptr || array == nullptr || consumer_stream == 0 ||
        output == nullptr || output->columns == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "libcudf Arrow consumer input");
    }
    if (output->struct_size != sizeof(*output)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "libcudf Arrow consumer output ABI");
    }
    if (output->shape != CUGEO_GEOMETRY_CUDF_SHAPE_RELATION || output->reserved0 != 0 ||
        !zero_words(output->reserved)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "libcudf Arrow consumer output table");
    }
    auto const stream_handle =
        reinterpret_cast<cudaStream_t>(consumer_stream);
    auto const driver_stream = reinterpret_cast<CUstream>(stream_handle);
    ConsumerContextScope context_scope{driver_stream};
    rmm::mr::cuda_memory_resource resource;
    auto imported = ::cudf::from_arrow_device(
        schema, array, ::cuda::stream_ref{stream_handle},
        rmm::device_async_resource_ref{resource});
    if (imported == nullptr || imported->num_rows() < 0 ||
        imported->num_columns() < 0 ||
        static_cast<std::uint64_t>(imported->num_rows()) != output->row_count ||
        static_cast<std::uint64_t>(imported->num_columns()) !=
            output->column_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                        "libcudf Arrow consumer output shape");
    }
    if (output->row_count >
        static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "libcudf Arrow consumer row count");
    }
    auto const rows = static_cast<std::size_t>(output->row_count);
    auto const mask_words =
        (rows + sizeof(::cudf::bitmask_type) * 8 - 1) /
        (sizeof(::cudf::bitmask_type) * 8);
    auto const column_count = static_cast<std::size_t>(output->column_count);
    if (mask_words != 0 &&
        column_count > std::numeric_limits<std::size_t>::max() / mask_words) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "libcudf Arrow consumer mask extent");
    }
    std::pmr::vector<::cudf::bitmask_type> host_masks(
        column_count * mask_words, ::cudf::bitmask_type{},
        std::pmr::get_default_resource());
    std::pmr::vector<std::uint8_t> mask_present(
        column_count, 0, std::pmr::get_default_resource());
    for (std::size_t index = 0; index < column_count; ++index) {
      auto& destination = output->columns[index];
      if (destination.struct_size != sizeof(destination) ||
          destination.geometry_type != 0 || !zero_words(destination.reserved) ||
          destination.row_count != output->row_count ||
          destination.nullable > 1) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                          "libcudf Arrow consumer output column");
      }
      auto const width = test_type_width(destination.logical_type);
      if (rows > std::numeric_limits<std::size_t>::max() / width ||
          destination.values_bytes != rows * width ||
          (destination.values_bytes != 0 && destination.values == nullptr) ||
          destination.validity_bytes != rows ||
          (rows != 0 && destination.validity == nullptr)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                          "libcudf Arrow consumer output span");
      }
      auto const column = imported->column(static_cast<::cudf::size_type>(index));
      if (column.offset() != 0 ||
          column.type().id() != test_cudf_type(destination.logical_type) ||
          (destination.nullable == 0 && column.has_nulls())) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                          "libcudf Arrow consumer imported column");
      }
      if (destination.values_bytes != 0) {
        require_cuda(cudaMemcpyAsync(destination.values, column.head<void>(),
                                     static_cast<std::size_t>(destination.values_bytes),
                                     cudaMemcpyDeviceToHost, stream_handle),
                     "libcudf Arrow consumer values copy");
      }
      if (column.null_mask() != nullptr && mask_words != 0) {
        mask_present[index] = 1;
        require_cuda(cudaMemcpyAsync(host_masks.data() + index * mask_words, column.null_mask(),
                                     mask_words * sizeof(::cudf::bitmask_type),
                                     cudaMemcpyDeviceToHost, stream_handle),
                     "libcudf Arrow consumer validity copy");
      }
    }
    imported.reset();
    require_cuda(cudaStreamSynchronize(stream_handle), "libcudf Arrow consumer synchronization");
    constexpr auto bits_per_word = sizeof(::cudf::bitmask_type) * 8;
    for (std::size_t index = 0; index < column_count; ++index) {
      auto* validity = output->columns[index].validity;
      for (std::size_t row = 0; row < rows; ++row) {
        validity[row] =
            mask_present[index] == 0
                ? 1
                : static_cast<std::uint8_t>(
                      (host_masks[index * mask_words + row / bits_per_word] >>
                       (row % bits_per_word)) &
                      1);
      }
    }
    context_scope.finish();
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_context_memory_telemetry(
    cugeo_geometry_cudf_context const* context,
    cugeo_geometry_cudf_test_context_memory_snapshot* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf;
  using namespace cugeo::geometry::cudf::detail;
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "context memory telemetry output");
  }
  return boundary(diagnostic, [&] {
    require_output_header(*output, "context memory telemetry ABI");
    clear_payload_preserve_header(output);
    if (context == nullptr || context->native_state() == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "context memory telemetry input");
    }
    auto const snapshot =
        static_cast<NativeContextState*>(context->native_state())
            ->memory()
            .telemetry();
    static_assert(static_cast<std::size_t>(memory_category::count) ==
                  CUGEO_GEOMETRY_CUDF_TEST_MEMORY_CATEGORY_COUNT);
    output->admitted_device_bytes = snapshot.admitted_device_bytes;
    output->available_device_bytes = snapshot.available_device_bytes;
    output->live_queries = snapshot.live_queries;
    output->admitted_queries = snapshot.admitted_queries;
    output->live_input_reservations = snapshot.live_input_reservations;
    output->unique_external_input_allocations =
        snapshot.unique_external_input_allocations;
    output->live_result_reservations = snapshot.live_result_reservations;
    output->published_result_reservations =
        snapshot.published_result_reservations;
    output->retired_result_reservations =
        snapshot.retired_result_reservations;
    output->live_export_reservations = snapshot.live_export_reservations;
    output->peak_live_export_reservations =
        snapshot.peak_live_export_reservations;
    output->admitted_export_reservations =
        snapshot.admitted_export_reservations;
    output->rejected_export_reservations =
        snapshot.rejected_export_reservations;
    output->live_export_resource_adaptors =
        snapshot.live_export_resource_adaptors;
    output->constructed_export_resource_adaptors =
        snapshot.constructed_export_resource_adaptors;
    output->destroyed_export_resource_adaptors =
        snapshot.destroyed_export_resource_adaptors;
    for (std::size_t index = 0; index < snapshot.categories.size(); ++index) {
      output->categories[index] = {
          snapshot.categories[index].live,
          snapshot.categories[index].peak,
          snapshot.categories[index].total};
    }
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_memory_telemetry(
    cugeo_geometry_cudf_result const* result,
    cugeo_geometry_cudf_test_result_memory_snapshot* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf;
  using namespace cugeo::geometry::cudf::detail;
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "result memory telemetry output");
  }
  return boundary(diagnostic, [&] {
    require_output_header(*output, "result memory telemetry ABI");
    clear_payload_preserve_header(output);
    if (result == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "result memory telemetry input");
    }
    auto const snapshot = result->state().memory_telemetry();
    output->result_id = snapshot.result_id;
    output->external_envelope_bytes =
        snapshot.execution_envelope.external_device_bytes;
    output->spatial_envelope_bytes =
        snapshot.execution_envelope.spatial_device_bytes;
    output->relational_envelope_bytes =
        snapshot.execution_envelope.relational_device_bytes;
    output->retained_spatial_device_bytes =
        snapshot.retained_spatial_device_bytes;
    output->peak_spatial_device_bytes = snapshot.peak_spatial_device_bytes;
    output->retained_relational_device_bytes =
        snapshot.retained_relational_device_bytes;
    output->unique_relational_allocations =
        snapshot.unique_relational_allocations;
    output->export_device_ceiling_bytes =
        snapshot.export_device_ceiling_bytes;
    output->relational_charged_live_bytes =
        snapshot.relational.charged_live_bytes;
    output->relational_upstream_live_bytes =
        snapshot.relational.upstream_live_bytes;
    output->relational_upstream_peak_bytes =
        snapshot.relational.upstream_peak_bytes;
    output->relational_upstream_total_bytes =
        snapshot.relational.upstream_total_bytes;
    output->relational_upstream_live_allocations =
        snapshot.relational.upstream_live_allocations;
    output->relational_upstream_peak_allocations =
        snapshot.relational.upstream_peak_allocations;
    output->relational_upstream_total_allocations =
        snapshot.relational.upstream_total_allocations;
  });
}

namespace {

std::mutex pinned_resource_observer_mutex;
std::optional<rmm::host_device_async_resource_ref> pinned_resource_observer;

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_resource_capture(
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    std::lock_guard lock{pinned_resource_observer_mutex};
    // Tests that share one process capture once; a later capture confirms
    // that the process resource is still the one first observed.
    if (pinned_resource_observer.has_value()) {
      if (*pinned_resource_observer != ::cudf::get_pinned_memory_resource()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                          "libcudf pinned-memory resource changed");
      }
      return;
    }
    pinned_resource_observer.emplace(::cudf::get_pinned_memory_resource());
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_resource_verify(
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    std::lock_guard lock{pinned_resource_observer_mutex};
    if (!pinned_resource_observer.has_value() ||
        *pinned_resource_observer != ::cudf::get_pinned_memory_resource()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                        "libcudf pinned-memory resource changed");
    }
  });
}

namespace {

// While refusing, refuses every pinned-host allocation the way RMM reports a
// failed cudaHostAlloc; otherwise passes allocations to the replaced
// resource. Copies share the switch, the refusal counter and the replaced
// resource.
class RefusingPinnedHostResource final {
 public:
  struct State {
    rmm::host_device_async_resource_ref previous;
    std::atomic<bool> refusing{true};
    std::atomic<std::uint64_t> refusals{};
  };
  explicit RefusingPinnedHostResource(State& state) noexcept : state_{&state} {}

  void* allocate(::cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    if (!state_->refusing.load(std::memory_order_acquire)) {
      return state_->previous.allocate(stream, bytes, alignment);
    }
    state_->refusals.fetch_add(1, std::memory_order_relaxed);
    throw rmm::bad_alloc{"CUDA error (failed to allocate " +
                         std::to_string(bytes) +
                         " bytes): cudaErrorInvalidValue invalid argument "
                         "(injected pinned-host refusal)"};
  }
  void deallocate(::cuda::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    state_->previous.deallocate(stream, ptr, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes,
                      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    return allocate(::cuda::stream_ref{cudaStreamLegacy}, bytes, alignment);
  }
  void deallocate_sync(void* ptr, std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    state_->previous.deallocate_sync(ptr, bytes, alignment);
  }
  bool operator==(RefusingPinnedHostResource const& other) const noexcept {
    return state_ == other.state_;
  }
  bool operator!=(RefusingPinnedHostResource const& other) const noexcept {
    return state_ != other.state_;
  }
  friend void get_property(RefusingPinnedHostResource const&,
                           ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(RefusingPinnedHostResource const&,
                           ::cuda::mr::host_accessible) noexcept {}

 private:
  State* state_;
};

std::mutex pinned_refusal_mutex;
RefusingPinnedHostResource::State* pinned_refusal_state{};

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_host_refuse(
    std::uint32_t refuse, cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    std::lock_guard lock{pinned_refusal_mutex};
    if (pinned_refusal_state == nullptr) {
      if (refuse == 0) return;
      // Process lifetime, like any installed process resource.
      auto* state = new RefusingPinnedHostResource::State{
          ::cudf::get_pinned_memory_resource()};
      auto* resource = new RefusingPinnedHostResource{*state};
      ::cudf::set_pinned_memory_resource(*resource);
      pinned_refusal_state = state;
    }
    pinned_refusal_state->refusing.store(refuse != 0, std::memory_order_release);
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_host_refusals(
    std::uint64_t* refusals, cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (refusals == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "pinned-host refusal output");
    }
    std::lock_guard lock{pinned_refusal_mutex};
    *refusals = pinned_refusal_state == nullptr
                    ? 0
                    : pinned_refusal_state->refusals.load();
  });
}

namespace {

// While refusing, refuses every request as host memory exhaustion does;
// otherwise serves it from new/delete.
class TogglePageable final : public std::pmr::memory_resource {
 public:
  std::atomic<bool> refusing{true};

 private:
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    if (refusing.load(std::memory_order_acquire)) throw std::bad_alloc{};
    return std::pmr::new_delete_resource()->allocate(bytes, alignment);
  }
  void do_deallocate(void* ptr, std::size_t bytes, std::size_t alignment) override {
    std::pmr::new_delete_resource()->deallocate(ptr, bytes, alignment);
  }
  [[nodiscard]] bool do_is_equal(std::pmr::memory_resource const& other) const noexcept override {
    return this == &other;
  }
};

std::mutex pageable_refusal_mutex;
TogglePageable* pageable_refusal{};

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_host_pageable_refuse(
    std::uint32_t refuse, cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    std::lock_guard lock{pageable_refusal_mutex};
    if (pageable_refusal == nullptr) {
      if (refuse == 0) return;
      RefusingPinnedHostResource::State* refusal{};
      {
        std::lock_guard refusal_lock{pinned_refusal_mutex};
        refusal = pinned_refusal_state;
      }
      if (refusal == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "cugeo_geometry_cudf_test_pinned_host_refuse has installed no refusing resource");
      }
      // Process lifetime, like any installed process resource.
      auto* pageable = new TogglePageable{};
      auto* refusing = new RefusingPinnedHostResource{*refusal};
      auto* state = new PinnedHostFallbackState{*refusing, pageable};
      auto* resource = new PinnedHostFallbackResource{*state};
      ::cudf::set_pinned_memory_resource(*resource);
      pageable_refusal = pageable;
    }
    pageable_refusal->refusing.store(refuse != 0, std::memory_order_release);
  });
}

namespace {
// The observer's teardown issues runtime calls on its stream. The stream's
// context is pushed when it can be, so those calls run in it rather than make
// a context current on the caller's thread; when the push fails, teardown runs
// in whatever context is current. The pop is best effort.
void destroy_observer_in_context(
    cugeo_geometry_cudf_test_current_resource_observer* observer) noexcept {
  CUcontext context{};
  auto const pushed =
      cuStreamGetCtx(observer->driver_stream(), &context) == CUDA_SUCCESS &&
      cuCtxPushCurrent(context) == CUDA_SUCCESS;
  cugeo::geometry::cudf::detail::destroy_object(observer);
  if (pushed) {
    CUcontext popped{};
    (void)cuCtxPopCurrent(&popped);
  }
}
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_consumer_context_fail_pop_once(
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return cugeo::geometry::cudf::detail::boundary(
      diagnostic, [] { consumer_pop_failure_armed.store(true); });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_current_resource_observer_create(
    std::uint64_t consumer_stream,
    cugeo_geometry_cudf_test_current_resource_observer** output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "current-resource observer output");
  }
  *output = nullptr;
  return boundary(diagnostic, [&] {
    auto const stream = reinterpret_cast<CUstream>(consumer_stream);
    ConsumerContextScope context_scope{stream};
    Unpublished<cugeo_geometry_cudf_test_current_resource_observer, &destroy_observer_in_context>
        observer{allocate_object<cugeo_geometry_cudf_test_current_resource_observer>(
            std::pmr::get_default_resource(), stream)};
    context_scope.finish();
    observer.publish(output);
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_current_resource_observer_telemetry(
    cugeo_geometry_cudf_test_current_resource_observer const* observer,
    cugeo_geometry_cudf_test_current_resource_telemetry* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    prepare_current_resource_output(output);
    if (observer == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "current-resource observer input");
    }
    ConsumerContextScope context_scope{observer->driver_stream()};
    if (!observer->snapshot(output)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "current-resource observer identity");
    }
    context_scope.finish();
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_current_resource_observer_release(
    cugeo_geometry_cudf_test_current_resource_observer* observer,
    cugeo_geometry_cudf_test_current_resource_telemetry* final_output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    prepare_current_resource_output(final_output);
    if (observer == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "current-resource observer input");
    }
    ConsumerContextScope context_scope{observer->driver_stream()};
    auto const clean = observer->finish();
    observer->fill(final_output);
    destroy_object(observer);
    context_scope.finish();
    if (!clean) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "current-resource isolation failure");
    }
  });
}
#endif
