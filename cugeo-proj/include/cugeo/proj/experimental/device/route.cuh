// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/error.hpp>
#include <cugeo/proj/experimental/device/detail/route_row.cuh>
#include <cugeo/proj/experimental/device/result.cuh>
#include <cugeo/proj/device_route_experimental.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace cugeo::proj::experimental::device_v1 {

inline constexpr unsigned route_api_version = CUGEO_PROJ_DEVICE_ROUTE_API_VERSION;

struct coordinate3d final {
  double x;
  double y;
  double z;
};

// Longitude/latitude radians and ellipsoidal height metres to ECEF metres.
// The caller supplies finite coordinates and valid ellipsoid parameters.
__device__ __forceinline__ coordinate3d cartesian(
    const cugeo_proj_device_route_cartesian_v1 &ellipsoid,
    coordinate3d input) noexcept {
  detail::route::cartesian(ellipsoid, input.x, input.y, input.z);
  return input;
}

// ECEF metres to longitude/latitude radians and ellipsoidal height metres.
// The caller supplies finite coordinates and valid ellipsoid parameters.
__device__ __forceinline__ coordinate3d geodetic(
    const cugeo_proj_device_route_cartesian_v1 &ellipsoid,
    coordinate3d input) noexcept {
  detail::route::geodetic(ellipsoid, input.x, input.y, input.z);
  return input;
}

struct result3d final {
  coordinate3d coordinate;
  row_status status;
  std::uint8_t output_valid;
  std::uint8_t failure;
  std::uint8_t reserved[5];
};

// A non-owning view of leased device tables. Pass it to kernels by value.
class route_view final {
 public:
  [[nodiscard]] __host__ __device__ const cugeo_proj_device_route_view_v1 &
  native() const noexcept {
    return view_;
  }

 private:
  friend class route_lease;
  explicit route_view(const cugeo_proj_device_route_view_v1 &view) noexcept
      : view_(view) {}
  cugeo_proj_device_route_view_v1 view_;
};

// Owns one lease on a prepared route's device tables. Destruction does not
// synchronize; every kernel and graph that reads the view must be complete or
// destroyed first.
class route_lease final {
 public:
  [[nodiscard]] static route_lease acquire(
      const cugeo_proj_route_prepared *prepared) {
    cugeo_proj_device_route_view_v1 view{};
    cugeo_proj_device_route_lease_v1 *lease = nullptr;
    auto native_error = cugeo::proj::detail::native_error();
    cugeo::proj::detail::throw_error(
        cugeo_proj_experimental_device_route_lease_v1(prepared, &view, &lease,
                                                   &native_error),
        native_error);
    route_lease owner(lease, view);
    if (view.abi_size != sizeof(view) ||
        view.api_version != route_api_version) {
      throw error(error_code::unsupported,
                  "device route view does not match this header version");
    }
    return owner;
  }

  route_lease(route_lease &&other) noexcept
      : lease_(std::exchange(other.lease_, nullptr)), view_(other.view_) {}

  route_lease &operator=(route_lease &&other) noexcept {
    if (this != &other) {
      cugeo_proj_experimental_device_route_lease_release_v1(lease_);
      lease_ = std::exchange(other.lease_, nullptr);
      view_ = other.view_;
    }
    return *this;
  }

  route_lease(const route_lease &) = delete;
  route_lease &operator=(const route_lease &) = delete;

  ~route_lease() { cugeo_proj_experimental_device_route_lease_release_v1(lease_); }

  [[nodiscard]] route_view view() const noexcept { return route_view(view_); }

 private:
  route_lease(cugeo_proj_device_route_lease_v1 *lease,
              const cugeo_proj_device_route_view_v1 &view) noexcept
      : lease_(lease), view_(view) {}
  cugeo_proj_device_route_lease_v1 *lease_;
  cugeo_proj_device_route_view_v1 view_;
};

// One row through the leased route. Status, failure cause, validity, and
// quiet-NaN failed outputs follow cugeo_proj_route_enqueue.
__device__ __forceinline__ result3d transform(const route_view &route,
                                              coordinate3d input,
                                              bool input_valid = true) noexcept {
  result3d result{{NAN, NAN, NAN},
                  row_status::null_input,
                  0,
                  CUGEO_PROJ_ROW_FAILURE_NONE,
                  {0, 0, 0, 0, 0}};
  if (!input_valid) return result;
  result.output_valid = 1;
  const cugeo_proj_device_route_view_v1 &view = route.native();
  double x = input.x, y = input.y, z = input.z;
  const detail::route::row_outcome outcome = detail::route::transform_row(
      view.steps, view.step_count, view.grids, x, y, z);
  result.status = static_cast<row_status>(outcome.status);
  result.failure = outcome.failure;
  if (outcome.status == CUGEO_PROJ_ROW_OK) result.coordinate = {x, y, z};
  return result;
}

static_assert(std::is_trivially_copyable_v<route_view>);
static_assert(std::is_trivially_copyable_v<coordinate3d>);
static_assert(std::is_trivially_copyable_v<result3d>);
static_assert(sizeof(result3d) == 32);
static_assert(offsetof(result3d, status) == 24);
static_assert(offsetof(result3d, failure) == 26);

}  // namespace cugeo::proj::experimental::device_v1
