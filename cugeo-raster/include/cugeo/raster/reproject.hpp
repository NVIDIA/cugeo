// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cugeo/raster/dataset.hpp>
#include <cugeo/raster/rpc.hpp>
#include <cugeo/raster/warp.hpp>

namespace cugeo::raster {

class reproject_plan final
    : public detail::retryable_destroy_owner<cugeo_raster_reproject_plan,
          cugeo_raster_reproject_plan_close_v1> {
  using owner = detail::retryable_destroy_owner<cugeo_raster_reproject_plan,
      cugeo_raster_reproject_plan_close_v1>;
 public:
  static reproject_plan create(const cugeo_raster_reproject_options &options,
      std::size_t memory_budget_bytes=0, std::size_t retained_input_bytes=0) {
    detail::require_abi();
    cugeo_raster_reproject_plan *raw = nullptr;
    std::size_t retained = 0;
    auto failure = detail::error_record();
    const auto code = cugeo_raster_reproject_plan_create(&options, memory_budget_bytes, retained_input_bytes, &retained, &raw,&failure);
    reproject_plan result(raw, retained);
    detail::check(code,failure,"creating reproject plan failed");
    return result;
  }

  /// Retain the native RPC/height snapshot. Destination units/CRS and imagery
  /// schema are explicit; source coordinates remain WGS84 degrees/metres.
  static reproject_plan from_rpc(const rpc_transformer &rpc,
      std::size_t width,std::size_t height,std::size_t bands,std::uint32_t dtype,
      const cugeo_raster_grid &destination,const char *destination_crs,
      interpolation method=interpolation::nearest,
      std::optional<double> source_nodata=std::nullopt,double output_fill=0,
      nodata_policy nodata=nodata_policy::all_bands,
      invalid_output_policy invalid=invalid_output_policy::fill,
      std::size_t memory_budget_bytes=0, std::size_t retained_input_bytes=0) {
    detail::require_abi();
    cugeo_raster_reproject_plan *raw = nullptr;
    std::size_t retained = 0;
    auto failure = detail::error_record();
    const auto code = cugeo_raster_rpc_reproject_plan_create(rpc.native_handle(),width,height,
        bands,dtype,&destination,destination_crs,static_cast<std::uint32_t>(method),
        source_nodata.has_value()?1U:0U,source_nodata.value_or(0),output_fill,
        static_cast<std::uint32_t>(nodata),static_cast<std::uint32_t>(invalid), memory_budget_bytes, retained_input_bytes, &retained, &raw,&failure);
    reproject_plan result(raw, retained);
    detail::check(code,failure,"creating RPC reproject plan failed");
    return result;
  }

  cugeo_raster_compute_receipt_v1 host(const cugeo_raster_warp_io &io) const {
    cugeo_raster_compute_receipt_v1 result{};result.abi_size=sizeof(result);
    auto failure = detail::error_record();
    detail::check(cugeo_raster_reproject_host_with_receipt_v1(require_open("reproject plan closed"),
        &io,&result,&failure),failure,"host reprojection failed");
    return result;
  }
  std::size_t retained_host_bytes() const noexcept { return retained_; }

 private:
  std::size_t retained_ = 0;
  explicit reproject_plan(cugeo_raster_reproject_plan *raw, std::size_t retained) noexcept
      : owner(raw), retained_(retained) {}
};

class file_warp_execution final
    : public detail::retryable_destroy_async_owner<cugeo_raster_file_warp_execution,
          cugeo_raster_file_warp_execution_query,cugeo_raster_file_warp_execution_wait,
          cugeo_raster_file_warp_execution_close,std::uint32_t> {
  using owner = detail::retryable_destroy_async_owner<cugeo_raster_file_warp_execution,
      cugeo_raster_file_warp_execution_query,cugeo_raster_file_warp_execution_wait,
      cugeo_raster_file_warp_execution_close,std::uint32_t>;
 public:
  explicit file_warp_execution(cugeo_raster_file_warp_execution *raw,
      resource_lease inputs = {}, resource_lease buffers = {}) noexcept
      : owner(raw, std::move(buffers)), inputs_(std::move(inputs)) {}
  file_warp_execution(file_warp_execution &&) noexcept = default;
  file_warp_execution &operator=(file_warp_execution &&) noexcept = default;
  ~file_warp_execution() noexcept {
    try { close(); } catch (...) { std::terminate(); }
  }
  void close() { owner::close(); inputs_ = {}; }

  std::string receipt() const {
    return detail::copy_native_string([&](char *buffer,std::size_t capacity,std::size_t *required,
        cugeo_raster_error *failure) {
      return cugeo_raster_file_warp_execution_receipt(require_open("file execution closed"),
          buffer,capacity,required,failure);
    },"querying file warp receipt failed");
  }

  cugeo_raster_compute_receipt_v1 compute_receipt() const {
    cugeo_raster_compute_receipt_v1 result{};result.abi_size=sizeof(result);
    auto failure = detail::error_record();
    detail::check(cugeo_raster_file_warp_execution_compute(require_open("file execution closed"),
        &result,&failure),failure,"querying file warp compute receipt failed");
    return result;
  }
 private:
  resource_lease inputs_;
};

class file_warp final
    : public detail::retryable_destroy_owner<cugeo_raster_file_warp,cugeo_raster_file_warp_close> {
  using owner = detail::retryable_destroy_owner<cugeo_raster_file_warp,cugeo_raster_file_warp_close>;
 public:
  template<class Source>
  static file_warp create(const reproject_plan &geometry,const Source &source,
      const cugeo_raster_file_warp_options &options,
      std::optional<std::span<const std::uint32_t>> indexes=std::nullopt,std::size_t image_index=0) {
    if (indexes && indexes->empty()) detail::raise(error_code::invalid_argument,"file indexes are empty");
    cugeo_raster_file_warp *raw = nullptr;
    auto failure = detail::error_record();
    const auto input = source.file_source();
    const auto code = cugeo_raster_file_warp_create(geometry.native_handle(),&input,image_index,
        indexes?indexes->data():nullptr,indexes?indexes->size():0,&options,&raw,&failure);
    file_warp result(raw);
    detail::check(code,failure,"creating file warp failed");
    return result;
  }

  /// Positive-stride complete output; IO source fields are zero. Optional
  /// capacity describes complete retained output/auxiliary backings.
  file_warp_execution host(const cugeo_raster_warp_io &io,
      std::optional<std::size_t> retained_output_bytes=std::nullopt) const {
    cugeo_raster_file_warp_execution *raw = nullptr;
    auto failure = detail::error_record();
    const auto code = cugeo_raster_file_warp_host(require_open("file warp closed"),&io,
        retained_output_bytes?1U:0U,retained_output_bytes.value_or(0),&raw,&failure);
    file_warp_execution result(raw);
    detail::check(code,failure,"host file warp failed");
    return result;
  }

  /// Device views, producer ordering and context remain caller-owned through
  /// completion. The native execution retains decode/map/sampling resources.
  file_warp_execution enqueue(const cugeo_raster_warp_io &io,std::uintptr_t stream,
      std::optional<std::size_t> retained_output_bytes=std::nullopt) const {
    cugeo_raster_file_warp_execution *raw = nullptr;
    auto failure = detail::error_record();
    const auto code = cugeo_raster_file_warp_cuda(require_open("file warp closed"),&io,
        retained_output_bytes?1U:0U,retained_output_bytes.value_or(0),stream,&raw,&failure);
    file_warp_execution result(raw);
    detail::check(code,failure,"device file warp failed");
    return result;
  }
 private:
  explicit file_warp(cugeo_raster_file_warp *raw) noexcept : owner(raw) {}
};
}
