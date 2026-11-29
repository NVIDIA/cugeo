// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/error.hpp>

#include <cstddef>
#include <string>

namespace cugeo::proj::detail {

template <typename Function, typename... Arguments>
[[nodiscard]] inline std::string query_string(Function function,
                                              Arguments... arguments) {
  std::size_t required = 0;
  auto native = native_error();
  throw_error(function(arguments..., nullptr, 0, &required, &native), native);
  if (required == 0) {
    throw error(error_code::internal_error,
                "cugeo-proj returned an invalid string size");
  }
  std::string value(required, '\0');
  native = native_error();
  throw_error(function(arguments..., value.data(), value.size(), &required, &native),
              native);
  if (required == 0 || required > value.size()) {
    throw error(error_code::internal_error,
                "cugeo-proj changed the required string size during retrieval");
  }
  value.resize(required - 1);
  return value;
}

}  // namespace cugeo::proj::detail
