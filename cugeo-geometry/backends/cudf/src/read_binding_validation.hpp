// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "cugeo/geometry/cudf/api.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory_resource>
#include <span>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail {

class ReadBindingValidator final {
 public:
  explicit ReadBindingValidator(std::pmr::memory_resource* resource)
      : inputs_(resource), sources_(resource), resource_(resource) {}

  // `records` are the Read's semantic records (capability first), already
  // validated record by record. `boundary_records` and `boundary_fields`
  // are the Read's stage boundary, which is the Read's output only in a READ
  // stage (`read_stage`); elsewhere they are not consulted.
  void validate(cugeo_geometry_cudf_program_operation const& read,
                std::span<cugeo_geometry_cudf_semantic_record const> records, bool read_stage,
                std::span<cugeo_geometry_cudf_semantic_record const> boundary_records,
                std::span<cugeo_geometry_cudf_program_field const> boundary_fields);

 private:
  using Words = std::array<std::uint64_t, 4>;
  struct Input {
    std::uint64_t shape{};
    std::pmr::string domain;
    Words contract{};
  };

  std::pmr::map<std::pmr::string, Input> inputs_;
  std::pmr::map<std::pair<std::pmr::string, std::uint32_t>, Words> sources_;
  std::pmr::memory_resource* resource_;
};

}
