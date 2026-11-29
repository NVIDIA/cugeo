// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <type_traits>
#include <utility>

namespace {

struct fake_native {
  bool complete = false;
  bool fail_wait_once = false;
  bool fail_release_once = false;
  int waits = 0;
  int releases = 0;
};

cugeo_raster_error_code fake_query(fake_native *value, int *complete,
                               cugeo_raster_error *) {
  *complete = value->complete ? 1 : 0;
  return CUGEO_RASTER_SUCCESS;
}

cugeo_raster_error_code fake_wait(fake_native *value, cugeo_raster_error *error) {
  ++value->waits;
  if (value->fail_wait_once) {
    value->fail_wait_once = false;
    error->code = CUGEO_RASTER_CUDA_ERROR;
    std::strcpy(error->message, "injected wait failure");
    return CUGEO_RASTER_CUDA_ERROR;
  }
  value->complete = true;
  return CUGEO_RASTER_SUCCESS;
}

void fake_release(fake_native *value) { ++value->releases; }

cugeo_raster_error_code fake_fallible_release(fake_native *value,
                                          cugeo_raster_error *error) {
  if (value->fail_release_once) {
    value->fail_release_once = false;
    error->code = CUGEO_RASTER_CUDA_ERROR;
    std::strcpy(error->message, "injected release failure");
    return CUGEO_RASTER_CUDA_ERROR;
  }
  ++value->releases;
  return CUGEO_RASTER_SUCCESS;
}

cugeo_raster_error_code fake_destroy(fake_native **value, cugeo_raster_error *error) {
  if ((*value)->fail_release_once) {
    (*value)->fail_release_once = false;
    error->code = CUGEO_RASTER_CUDA_ERROR;
    std::strcpy(error->message, "injected destroy failure");
    return CUGEO_RASTER_CUDA_ERROR;
  }
  ++(*value)->releases;
  *value = nullptr;
  return CUGEO_RASTER_SUCCESS;
}

class fake_draining_owner final
    : public cugeo::raster::detail::draining_async_owner<
          fake_native, fake_query, fake_wait, fake_release> {
 public:
  using owner = cugeo::raster::detail::draining_async_owner<
      fake_native, fake_query, fake_wait, fake_release>;
  explicit fake_draining_owner(fake_native *value) noexcept : owner(value) {}
};

class fake_retryable_owner final
    : public cugeo::raster::detail::retryable_async_owner<
          fake_native, fake_query, fake_wait, fake_fallible_release> {
 public:
  using owner = cugeo::raster::detail::retryable_async_owner<
      fake_native, fake_query, fake_wait, fake_fallible_release>;
  explicit fake_retryable_owner(fake_native *value,
                                cugeo::raster::resource_lease lease = {}) noexcept
      : owner(value, std::move(lease)) {}
};

class fake_destroy_owner final
    : public cugeo::raster::detail::retryable_destroy_async_owner<
          fake_native, fake_query, fake_wait, fake_destroy> {
 public:
  using owner = cugeo::raster::detail::retryable_destroy_async_owner<
      fake_native, fake_query, fake_wait, fake_destroy>;
  explicit fake_destroy_owner(fake_native *value) noexcept : owner(value) {}
};

void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "C++ async facade check failed: " << message << '\n';
    std::exit(1);
  }
}

template <typename Function>
void expect_error(cugeo::raster::error_code expected, Function &&function) {
  try {
    function();
  } catch (const cugeo::raster::error &caught) {
    require(caught.code() == expected, "unexpected error code");
    return;
  }
  require(false, "expected a cugeo::raster::error");
}

template <typename Owner, typename Native>
void check_empty_owner() {
  static_assert(!std::is_copy_constructible<Owner>::value,
                "native owners must be move-only");
  static_assert(std::is_nothrow_move_constructible<Owner>::value,
                "native owner moves must be noexcept");
  static_assert(std::is_nothrow_move_assignable<Owner>::value,
                "native owner move assignment must be noexcept");
  static_assert(std::is_nothrow_destructible<Owner>::value,
                "native owner destruction must be noexcept");
  static_assert(
      std::is_same<decltype(std::declval<Owner &>().native_handle()),
                   Native *>::value,
      "native_handle must return a non-owning mutable C handle");
  static_assert(
      std::is_same<decltype(std::declval<const Owner &>().native_handle()),
                   const Native *>::value,
      "const native_handle must return a non-owning const C handle");

  Owner first;
  require(!first.is_open() && first.native_handle() == nullptr,
          "default owner must be closed");
  Owner second(std::move(first));
  require(!first.is_open() && !second.is_open(),
          "moving a closed owner changed state");
  second.close();
}

template <typename Execution, typename Native>
void check_empty_execution() {
  check_empty_owner<Execution, Native>();
  Execution execution;
  expect_error(cugeo::raster::error_code::invalid_argument,
               [&execution] { (void)execution.query(); });
  expect_error(cugeo::raster::error_code::invalid_argument,
               [&execution] { execution.wait(); });
  execution.close();
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--surface") {
    std::cout
        << "owner cugeo::raster::memory::prepared_layout_copy sync\n"
        << "owner cugeo::raster::composite::host_session sync\n"
        << "owner cugeo::raster::ortho::file_execution sync\n"
        << "owner cugeo::raster::cuda::layout_copy_prepared retryable-close\n"
        << "owner cugeo::raster::cuda::layout_copy_execution query-wait-retryable-close\n"
        << "owner cugeo::raster::cuda::bip_allocation retryable-close\n"
        << "owner cugeo::raster::cuda::affine_prepared sync\n"
        << "owner cugeo::raster::cuda::affine_execution query-wait-draining-close\n"
        << "owner cugeo::raster::cuda::reproject_prepared sync\n"
        << "owner cugeo::raster::cuda::reproject_execution query-wait-draining-close\n"
        << "owner cugeo::raster::cuda::orthorect_prepared sync\n"
        << "owner cugeo::raster::cuda::orthorect_geometry query-wait-draining-close\n"
        << "owner cugeo::raster::cuda::orthorect_execution query-wait-retryable-close\n"
        << "owner cugeo::raster::cuda::composite_prepared sync\n"
        << "owner cugeo::raster::cuda::composite_session retryable-close\n"
        << "owner cugeo::raster::cuda::composite_execution query-wait-retryable-close\n"
        << "owner cugeo::raster::io::nvtiff::prepared sync\n"
        << "owner cugeo::raster::io::nvtiff::decode query-wait-draining-close\n"
        << "owner cugeo::raster::io::nvtiff::device_read_plan sync\n"
        << "owner cugeo::raster::io::nvtiff::device_read_prepared retryable-close\n"
        << "owner cugeo::raster::io::nvtiff::device_read_execution query-wait-retryable-close\n"
        << "owner cugeo::raster::io::nvtiff::device_read_pool retryable-close\n"
        << "owner cugeo::raster::io::nvimagecodec::decode query-wait-draining-close\n"
        << "owner cugeo::raster::io::jpeg2000::source retryable-close\n"
        << "owner cugeo::raster::io::jpeg2000::prepared retryable-close\n"
        << "owner cugeo::raster::io::jpeg2000::execution query-wait-retryable-close\n"
        << "owner cugeo::raster::io::jpeg2000::affine_prepared retryable-close\n"
        << "owner cugeo::raster::io::jpeg2000::affine_execution query-wait-retryable-close\n";
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--destructor-failure") {
    std::set_terminate([] { std::_Exit(77); });
    fake_native state{};
    state.fail_release_once = true;
    fake_retryable_owner doomed(&state);
    return 1;
  }
  if (argc == 2 &&
      std::string(argv[1]) == "--destroy-destructor-failure") {
    std::set_terminate([] { std::_Exit(77); });
    fake_native state{};
    state.fail_release_once = true;
    fake_destroy_owner doomed(&state);
    return 1;
  }
  check_empty_owner<cugeo::raster::memory::prepared_layout_copy,
                    cugeo_raster_prepared_layout_copy_host>();
  check_empty_owner<cugeo::raster::composite::host_session,
                    cugeo_raster_composite_host_session>();
  check_empty_owner<cugeo::raster::ortho::file_execution,
                    cugeo_raster_orthorect_file_execution>();
  check_empty_owner<cugeo::raster::cuda::layout_copy_prepared,
                    cugeo_raster_layout_cuda_prepared>();
  check_empty_execution<cugeo::raster::cuda::layout_copy_execution,
                        cugeo_raster_layout_cuda_execution>();
  check_empty_owner<cugeo::raster::cuda::bip_allocation,
                    cugeo_raster_cuda_bip_allocation>();
  check_empty_owner<cugeo::raster::cuda::affine_prepared, cugeo_raster_prepared>();
  check_empty_execution<cugeo::raster::cuda::affine_execution,
                        cugeo_raster_execution>();
  check_empty_owner<cugeo::raster::cuda::reproject_prepared,
                    cugeo_raster_reproject_prepared>();
  check_empty_execution<cugeo::raster::cuda::reproject_execution,
                        cugeo_raster_reproject_execution>();
  check_empty_owner<cugeo::raster::cuda::orthorect_prepared,
                    cugeo_raster_orthorect_prepared>();
  check_empty_execution<cugeo::raster::cuda::orthorect_geometry,
                        cugeo_raster_orthorect_geometry>();
  check_empty_execution<cugeo::raster::cuda::orthorect_execution,
                        cugeo_raster_orthorect_execution>();
  check_empty_owner<cugeo::raster::cuda::composite_prepared,
                    cugeo_raster_composite_prepared>();
  check_empty_owner<cugeo::raster::cuda::composite_session,
                    cugeo_raster_composite_cuda_session>();
  check_empty_execution<cugeo::raster::cuda::composite_execution,
                        cugeo_raster_composite_execution>();
  check_empty_owner<cugeo::raster::io::nvtiff::prepared,
                    cugeo_raster_nvtiff_prepared>();
  check_empty_execution<cugeo::raster::io::nvtiff::decode,
                        cugeo_raster_nvtiff_decode>();
  check_empty_owner<cugeo::raster::io::nvtiff::device_read_plan,
                    cugeo_raster_device_read_plan>();
  check_empty_owner<cugeo::raster::io::nvtiff::device_read_prepared,
                    cugeo_raster_device_read_prepared>();
  check_empty_owner<cugeo::raster::io::nvtiff::device_read_execution,
                    cugeo_raster_device_read_execution>();
  check_empty_owner<cugeo::raster::io::nvtiff::device_read_pool,
                    cugeo_raster_device_read_pool>();
  {
    cugeo::raster::io::nvtiff::device_read_execution execution;
    expect_error(cugeo::raster::error_code::invalid_argument,
                 [&execution] { (void)execution.query(); });
    cugeo_raster_device_read_result_v1 result{};
    result.abi_size = sizeof(result);
    expect_error(cugeo::raster::error_code::invalid_argument,
                 [&execution, &result] { (void)execution.wait(&result, 1); });
  }
  check_empty_execution<cugeo::raster::io::nvimagecodec::decode,
                        cugeo_raster_nvimagecodec_decode>();
  check_empty_owner<cugeo::raster::io::jpeg2000::source,
                    cugeo_raster_jpeg2000_source>();
  check_empty_owner<cugeo::raster::io::jpeg2000::prepared,
                    cugeo_raster_jpeg2000_prepared>();
  check_empty_execution<cugeo::raster::io::jpeg2000::execution,
                        cugeo_raster_jpeg2000_execution>();
  check_empty_owner<cugeo::raster::io::jpeg2000::affine_prepared,
                    cugeo_raster_jpeg2000_affine_prepared>();
  check_empty_execution<cugeo::raster::io::jpeg2000::affine_execution,
                        cugeo_raster_jpeg2000_affine_execution>();

  fake_native draining_state{};
  draining_state.fail_wait_once = true;
  fake_draining_owner draining(&draining_state);
  expect_error(cugeo::raster::error_code::cuda_error,
               [&draining] { draining.close(); });
  require(draining.is_open() && draining.native_handle() == &draining_state &&
              draining_state.releases == 0,
          "void-release owner did not retain a failed wait");
  draining.close();
  require(!draining.is_open() && draining_state.releases == 1,
          "void-release owner did not close after wait retry");

  fake_native retryable_state{};
  retryable_state.fail_release_once = true;
  fake_retryable_owner retryable(&retryable_state);
  expect_error(cugeo::raster::error_code::cuda_error,
               [&retryable] { retryable.close(); });
  require(retryable.is_open() &&
              retryable.native_handle() == &retryable_state &&
              retryable_state.waits == 0 && retryable_state.releases == 0,
          "fallible-release close waited or lost its handle on failure");
  retryable.close();
  require(!retryable.is_open() && retryable_state.waits == 0 &&
              retryable_state.releases == 1,
          "fallible-release close waited or did not succeed on retry");

  auto retained_resource = std::make_shared<int>(7);
  std::weak_ptr<int> observed_resource = retained_resource;
  cugeo::raster::resource_lease lease;
  lease.retain(retained_resource);
  retained_resource.reset();
  fake_native retained_state{};
  retained_state.fail_release_once = true;
  fake_retryable_owner retained(&retained_state, std::move(lease));
  expect_error(cugeo::raster::error_code::cuda_error,
               [&retained] { retained.close(); });
  require(!observed_resource.expired(),
          "failed async close released the C++ resource lease");
  retained.close();
  require(observed_resource.expired(),
          "successful async close retained the C++ resource lease");

  fake_native destroy_state{};
  destroy_state.fail_release_once = true;
  fake_destroy_owner destroy(&destroy_state);
  expect_error(cugeo::raster::error_code::cuda_error,
               [&destroy] { destroy.close(); });
  require(destroy.is_open() && destroy.native_handle() == &destroy_state &&
              destroy_state.releases == 0,
          "pointer-to-pointer owner lost its handle on failure");
  destroy.close();
  require(!destroy.is_open() && destroy_state.releases == 1,
          "pointer-to-pointer owner did not close after retry");

  std::array<std::uint16_t, 6> source = {1, 2, 3, 4, 5, 6};
  std::array<std::uint16_t, 6> destination{};
  cugeo_raster_layout_copy_io_v1 io{};
  io.abi_size = sizeof(io);
  io.source_residency = CUGEO_RASTER_RESIDENCY_HOST;
  io.destination_residency = CUGEO_RASTER_RESIDENCY_HOST;
  io.source = cugeo::raster::raster_view<const std::uint16_t>::packed_bip(
                  source.data(), source.size(), 2, 1, 3)
                  .native_warp_view();
  io.destination = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bsq(
                       destination.data(), destination.size(), 2, 1, 3)
                       .native_warp_view();
  cugeo_raster_prepared_layout_copy_options_v1 options{};
  options.abi_size = sizeof(options);
  options.policy = CUGEO_RASTER_PREPARED_LAYOUT_COPY_SERIAL;
  options.memory_budget_bytes = UINT64_MAX;
  cugeo_raster_prepared_layout_copy_memory_v1 memory{};
  memory.abi_size = sizeof(memory);
  auto prepared =
      cugeo::raster::memory::prepared_layout_copy::create(io, options, &memory);
  require(prepared.is_open() && prepared.native_handle() != nullptr,
          "prepared host layout-copy owner is empty");
  const cugeo_raster_prepared_layout_copy_receipt_v1 receipt =
      prepared.execute(io);
  const std::array<std::uint16_t, 6> expected = {1, 4, 2, 5, 3, 6};
  require(destination == expected,
          "prepared C++ layout copy disagreed with BSQ oracle");
  require(receipt.copy.conversion_bytes == 12 &&
              receipt.execution_allocation_count == 0,
          "prepared C++ layout-copy receipt mismatch");
  prepared.close();
  prepared.close();

  auto warp = cugeo::raster::affine_warp::create<std::uint16_t>(
      2, 1, 2, 1, 3, {0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
  expect_error(cugeo::raster::error_code::cuda_unavailable, [&warp] {
    (void)cugeo::raster::cuda::affine_prepared::create(
        warp, cugeo::raster::cuda_context_ref(1));
  });

  std::cout << "C++20 prepared/async RAII facade passed\n";
  return 0;
}
