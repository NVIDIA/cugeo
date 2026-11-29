// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fails operator new inside libcudf's real default pinned-resource
// construction. Other libraries and allocations outside that call pass
// through. The zero-sized retry can be allowed or refused independently.
#include <cudf/utilities/pinned_memory.hpp>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <cstddef>
#include <cstdlib>
#include <new>

namespace {

thread_local bool armed = false;
thread_local bool refuse_poolless = false;
thread_local bool requested_fired = false;
thread_local bool poolless_fired = false;
thread_local bool* active_failure = nullptr;
thread_local void* construction_image = nullptr;

void* image_of(void const* address) {
  Dl_info info{};
  return ::dladdr(address, &info) != 0 ? info.dli_fbase : nullptr;
}

}

extern "C" void pinned_pool_construction_arm(int fail_poolless) {
  requested_fired = false;
  poolless_fired = false;
  refuse_poolless = fail_poolless != 0;
  armed = true;
}

extern "C" void pinned_pool_construction_disarm() { armed = false; }
extern "C" int pinned_pool_construction_requested_fired() { return requested_fired; }
extern "C" int pinned_pool_construction_poolless_fired() { return poolless_fired; }

[[gnu::noinline]] void* operator new(std::size_t bytes) {
  static auto const real = cugeo::geometry::cuda::test_support::next_symbol<void* (*)(std::size_t)>(
      "_Znwm");
  if (active_failure != nullptr &&
      image_of(__builtin_return_address(0)) == construction_image) {
    *active_failure = true;
    throw std::bad_alloc{};
  }
  return real(bytes);
}

namespace cudf {

bool config_default_pinned_memory_resource(pinned_mr_options const& options) {
  static auto const real = [] {
    Dl_info info{};
    if (::dladdr(reinterpret_cast<void const*>(&config_default_pinned_memory_resource),
                 &info) == 0 || info.dli_sname == nullptr) {
      std::abort();
    }
    return cugeo::geometry::cuda::test_support::next_symbol<
        decltype(&config_default_pinned_memory_resource)>(info.dli_sname);
  }();
  struct Scope final {
    bool* previous = active_failure;
    ~Scope() { active_failure = previous; }
  } scope;
  construction_image = image_of(reinterpret_cast<void const*>(real));
  bool const poolless = options.pool_size.has_value() && *options.pool_size == 0;
  active_failure = !armed || (poolless && !refuse_poolless)
                       ? nullptr
                       : (poolless ? &poolless_fired : &requested_fired);
  return real(options);
}

}
