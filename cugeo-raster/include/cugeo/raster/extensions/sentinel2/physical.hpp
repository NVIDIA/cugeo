// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cugeo/raster/geolocation.hpp>

namespace cugeo::raster::extensions::sentinel2 {

class physical_grid : public detail::retryable_destroy_owner<
    cugeo_raster_sentinel2_physical_grid,cugeo_raster_sentinel2_physical_grid_close> {
  using owner=detail::retryable_destroy_owner<cugeo_raster_sentinel2_physical_grid,cugeo_raster_sentinel2_physical_grid_close>;
 public:
  physical_grid(physical_grid&&) noexcept=default;
  physical_grid& operator=(physical_grid&&) noexcept=default;
  void enqueue() const {
    auto error=detail::error_record();
    detail::check(cugeo_raster_sentinel2_physical_grid_enqueue_cuda(owner::require_open("physical grid is closed"),&error),error,"physical enqueue failed");
  }
  bool query() const {
    std::uint32_t complete=0; auto error=detail::error_record();
    detail::check(cugeo_raster_sentinel2_physical_grid_query(owner::require_open("physical grid is closed"),&complete,&error),error,"physical query failed");
    return complete!=0;
  }
  void wait() const {
    auto error=detail::error_record();
    detail::check(cugeo_raster_sentinel2_physical_grid_wait(owner::require_open("physical grid is closed"),&error),error,"physical wait failed");
  }
  cugeo_raster_sentinel2_physical_grid_fields fields() const {
    cugeo_raster_sentinel2_physical_grid_fields fields{}; fields.abi_size=sizeof(fields);
    auto error=detail::error_record();
    detail::check(cugeo_raster_sentinel2_physical_grid_get_fields(owner::require_open("physical grid is closed"),&fields,&error),error,"physical fields failed");
    return fields;
  }
  geolocation_grid geolocation() const {
    cugeo_raster_geolocation_grid* handle=nullptr; auto error=detail::error_record();
    auto code=cugeo_raster_sentinel2_physical_grid_geolocation(owner::require_open("physical grid is closed"),&handle,&error);
    geolocation_grid result(handle,{},0);
    detail::check(code,error,"physical geolocation adoption failed"); return result;
  }
 private:
  friend class physical_model;
  explicit physical_grid(cugeo_raster_sentinel2_physical_grid* handle):owner(handle) {}
};

class physical_model : public detail::retryable_destroy_owner<
    cugeo_raster_sentinel2_physical_model,cugeo_raster_sentinel2_physical_close> {
  using owner=detail::retryable_destroy_owner<cugeo_raster_sentinel2_physical_model,cugeo_raster_sentinel2_physical_close>;
 public:
  physical_model(physical_model&&) noexcept=default;
  physical_model& operator=(physical_model&&) noexcept=default;
  static physical_model prepare(const char* configuration) {
    cugeo_raster_sentinel2_physical_model* handle=nullptr; auto error=detail::error_record();
    auto code=cugeo_raster_sentinel2_physical_prepare(configuration,&handle,&error);
    physical_model result(handle); detail::check(code,error,"physical preparation failed"); return result;
  }
  std::string inspect() const {
    return detail::copy_native_string([&](char* buffer,std::size_t capacity,std::size_t* required,cugeo_raster_error* error) {
      return cugeo_raster_sentinel2_physical_inspect(owner::require_open("physical model is closed"),buffer,capacity,required,error);
    },"physical inspection failed");
  }
  physical_grid prepare_grid(const cugeo_raster_sentinel2_physical_grid_request& request,cuda_context_ref context,cuda_stream_ref stream) const {
    cugeo_raster_sentinel2_physical_grid* handle=nullptr; auto error=detail::error_record();
    auto code=cugeo_raster_sentinel2_physical_grid_prepare_cuda(owner::require_open("physical model is closed"),&request,
        context.native_handle(),stream.native_handle(),&handle,&error);
    physical_grid result(handle); detail::check(code,error,"physical CUDA preparation failed"); return result;
  }
 private:
  explicit physical_model(cugeo_raster_sentinel2_physical_model* handle):owner(handle) {}
};
} // namespace cugeo::raster::extensions::sentinel2
