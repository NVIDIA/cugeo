// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cugeo/raster/detail/core.hpp>

namespace cugeo::raster {

struct rpc_coordinates {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<std::uint8_t> status;
};

struct rpc_uncertainty {
  std::vector<std::array<double, 37>> values;
  std::vector<std::array<std::uint32_t, 3>> statuses;
};

class rpc_uncertainty_execution final
    : public detail::retryable_destroy_async_owner<cugeo_raster_rpc_uncertainty_execution,
          cugeo_raster_rpc_uncertainty_execution_query, cugeo_raster_rpc_uncertainty_execution_wait,
          cugeo_raster_rpc_uncertainty_execution_close, std::uint32_t> {
  using owner = detail::retryable_destroy_async_owner<cugeo_raster_rpc_uncertainty_execution,
      cugeo_raster_rpc_uncertainty_execution_query, cugeo_raster_rpc_uncertainty_execution_wait,
      cugeo_raster_rpc_uncertainty_execution_close, std::uint32_t>;
 public:
  explicit rpc_uncertainty_execution(cugeo_raster_rpc_uncertainty_execution *raw) noexcept : owner(raw) {}
};

class rpc_model final
    : public detail::retryable_destroy_owner<cugeo_raster_sensor_model,
          cugeo_raster_sensor_model_close_v1> {
  using owner = detail::retryable_destroy_owner<cugeo_raster_sensor_model,
      cugeo_raster_sensor_model_close_v1>;
 public:
  static rpc_model from_geotiff(const std::array<double,92> &values,
      const std::array<double,6> *correction = nullptr) {
    cugeo_raster_rpc_model_v1 descriptor{};
    descriptor.abi_size = sizeof(descriptor);
    std::memcpy(descriptor.values,values.data(),sizeof(descriptor.values));
    cugeo_raster_sensor_model *raw = nullptr;
    auto failure = detail::error_record();
    auto code = cugeo_raster_sensor_model_create_rpc(&descriptor,
        correction ? correction->data() : nullptr,&raw,&failure);
    rpc_model result(raw);
    detail::check(code,failure,"RPC sensor creation failed");
    return result;
  }

  void uncertainty_host_into(const cugeo_raster_rpc_uncertainty_options &options,
      std::span<const std::array<double,3>> points,
      std::span<const std::array<double,41>> noise, std::span<const std::uint8_t> known,
      std::span<std::array<double,37>> values, std::span<std::array<std::uint32_t,3>> statuses) const {
    if(points.size()!=noise.size() || points.size()!=known.size())
      detail::raise(error_code::buffer_error,"RPC uncertainty input lengths differ");
    auto failure = detail::error_record();
    detail::check(cugeo_raster_sensor_model_uncertainty_host(require_open("RPC model closed"),
        &options,points.size(),points.empty()?nullptr:points[0].data(),noise.empty()?nullptr:noise[0].data(),
        known.data(),values.empty()?nullptr:values[0].data(),values.size()*37,
        statuses.empty()?nullptr:statuses[0].data(),statuses.size()*3,&failure),failure,"RPC uncertainty host execution failed");
  }

  rpc_uncertainty uncertainty_host(const cugeo_raster_rpc_uncertainty_options &options,
      std::span<const std::array<double,3>> points,
      std::span<const std::array<double,41>> noise, std::span<const std::uint8_t> known) const {
    rpc_uncertainty result{std::vector<std::array<double,37>>(points.size()),
        std::vector<std::array<std::uint32_t,3>>(points.size())};
    uncertainty_host_into(options,points,noise,known,result.values,result.statuses);
    return result;
  }

  // Arrays, stream and context stay live through execution close.
  rpc_uncertainty_execution enqueue_uncertainty(const cugeo_raster_rpc_uncertainty_options &options,
      std::size_t count,const double *points,const double *noise,const std::uint8_t *known,
      double *values,std::size_t capacity,std::uint32_t *statuses,std::size_t status_capacity,
      std::uintptr_t stream,std::size_t budget) const {
    cugeo_raster_rpc_uncertainty_execution *raw=nullptr;
    auto failure=detail::error_record();
    auto code=cugeo_raster_sensor_model_uncertainty_cuda(require_open("RPC model closed"),
        &options,count,points,noise,known,values,capacity,statuses,status_capacity,stream,budget,&raw,&failure);
    rpc_uncertainty_execution result(raw);
    detail::check(code,failure,"RPC uncertainty device execution failed");
    return result;
  }
 private:
  explicit rpc_model(cugeo_raster_sensor_model *raw) noexcept : owner(raw) {}
};

class rpc_execution final
    : public detail::retryable_destroy_async_owner<cugeo_raster_rpc_execution,
          cugeo_raster_rpc_execution_query, cugeo_raster_rpc_execution_wait,
          cugeo_raster_rpc_execution_close, std::uint32_t> {
  using owner = detail::retryable_destroy_async_owner<cugeo_raster_rpc_execution,
      cugeo_raster_rpc_execution_query, cugeo_raster_rpc_execution_wait,
      cugeo_raster_rpc_execution_close, std::uint32_t>;
 public:
  explicit rpc_execution(cugeo_raster_rpc_execution *raw) noexcept : owner(raw) {}
};

class rpc_transformer final
    : public detail::retryable_destroy_owner<cugeo_raster_rpc_transformer,
          cugeo_raster_rpc_transformer_close> {
  using owner = detail::retryable_destroy_owner<cugeo_raster_rpc_transformer,
      cugeo_raster_rpc_transformer_close>;
 public:
  static rpc_transformer create(const std::string &metadata,
      cugeo_raster_rpc_preparation preparation,
      const std::string &options = "[]", std::uint32_t policy = 0,
      const std::array<double, 6> *correction = nullptr) {
    cugeo_raster_rpc_transformer *raw = nullptr;
    auto failure = detail::error_record();
    auto code = cugeo_raster_rpc_transformer_create(metadata.c_str(), options.c_str(), policy,
        static_cast<std::uint32_t>(preparation), correction ? correction->data() : nullptr,
        &raw, &failure);
    rpc_transformer result(raw);
    detail::check(code, failure, "creating RPC transformer failed");
    return result;
  }

  rpc_coordinates transform_host(std::span<const double> x,
      std::span<const double> y, std::span<const double> z,
      std::uint32_t direction = 0, std::uint32_t policy = 0) const {
    if (x.size() != y.size() || x.size() != z.size())
      detail::raise(error_code::invalid_argument, "RPC point lengths differ");
    rpc_coordinates result{std::vector<double>(x.size()), std::vector<double>(x.size()),
                           std::vector<std::uint8_t>(x.size())};
    auto failure = detail::error_record();
    detail::check(cugeo_raster_rpc_transformer_host(require_open("RPC transformer closed"),
        direction, policy, x.size(), x.data(), y.data(), z.data(), result.x.data(),
        result.y.data(), result.status.data(), &failure), failure, "RPC host transform failed");
    return result;
  }

  cugeo_raster_grid suggested_output(std::size_t width, std::size_t height,
      const char *target_crs, const cugeo_raster_grid_override &request) const {
    cugeo_raster_grid result{};
    result.abi_size = sizeof(result);
    auto failure = detail::error_record();
    detail::check(cugeo_raster_rpc_suggested_output(require_open("RPC transformer closed"),
        width, height, target_crs, &request, &result, &failure), failure,
        "RPC suggested output failed");
    return result;
  }

  // Device buffers and context remain caller-owned through completion.
  rpc_execution enqueue(std::size_t count, const double *x, const double *y,
      const double *z, double *out_x, double *out_y, std::uint8_t *status,
      std::uintptr_t stream, std::size_t budget, std::uint32_t direction = 0) const {
    cugeo_raster_rpc_execution *raw = nullptr;
    auto failure = detail::error_record();
    auto code = cugeo_raster_rpc_transformer_cuda(require_open("RPC transformer closed"),
        direction, count, x, y, z, out_x, out_y, status, stream, budget, &raw, &failure);
    rpc_execution result(raw);
    detail::check(code, failure, "RPC device transform failed");
    return result;
  }
 private:
  explicit rpc_transformer(cugeo_raster_rpc_transformer *raw) noexcept : owner(raw) {}
};
}
