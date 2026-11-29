// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kml_format.hpp"
#include <cudf/column/column.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail::kml {
struct Survey { std::uint64_t rows{}; std::uint32_t families{}, axes{}; };
struct Features {
  rmm::device_buffer nodes, rows;
  Survey info;
};
struct Planned {
  Catalog catalog;
  rmm::device_buffer nodes;
  std::uint32_t node_count{};
};
Planned plan(int descriptor, std::string const& path, std::uint8_t const* bytes, std::uint64_t size,
             ::cuda::stream_ref, rmm::device_async_resource_ref);
void validate_xml(std::uint8_t const*, std::uint64_t, ::cuda::stream_ref, rmm::device_async_resource_ref);
Features features(rmm::device_buffer nodes, std::uint32_t node_count, std::uint32_t layer, std::uint8_t const* bytes,
                  ::cuda::stream_ref, rmm::device_async_resource_ref);
struct ColumnRequest { std::uint32_t field, type; };
std::vector<std::unique_ptr<::cudf::column>> columns(std::uint8_t const* bytes, Features const&,
    std::uint64_t first, std::uint64_t count, std::span<ColumnRequest const>,
    ::cuda::stream_ref, rmm::device_async_resource_ref);
struct Wkb { rmm::device_buffer offsets, chars, validity, rejected; };
Wkb wkb(std::uint8_t const* bytes, Features const&, std::uint64_t first, std::uint64_t count,
         ::cuda::stream_ref, rmm::device_async_resource_ref, bool admit);
void rejection_codes(rmm::device_buffer& conversion, std::uint8_t const* wkb,
                     ::cuda::stream_ref, rmm::device_async_resource_ref);
}
