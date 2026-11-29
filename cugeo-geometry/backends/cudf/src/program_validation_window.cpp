// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_validation_support.hpp"

#include "api_boundary.hpp"
#include "window_range_offset.hpp"

#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <set>
#include <vector>

namespace cugeo::geometry::cudf::detail::program_validation {
namespace {

bool arguments_admitted(std::uint32_t kind, std::uint64_t arguments) noexcept {
  switch (kind) {
    case CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER: case CUGEO_GEOMETRY_CUDF_WINDOW_RANK: case CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK:
    case CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK: case CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST: case CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS:
      return arguments == 0;
    case CUGEO_GEOMETRY_CUDF_WINDOW_LAG: case CUGEO_GEOMETRY_CUDF_WINDOW_LEAD:
      return arguments == 1 || arguments == 2;
    default:
      return arguments == 1;
  }
}

int bound_rank(std::uint64_t bound) noexcept {
  switch (bound) {
    case CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_PRECEDING: return 0;
    case CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING: return 1;
    case CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW: return 2;
    case CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING: return 3;
    case CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_FOLLOWING: return 4;
    default: return -1;
  }
}

bool offset_bound(std::uint64_t bound) noexcept {
  return bound == CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING || bound == CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING;
}

}

bool window_functions(cugeo_geometry_cudf_program_operation const& op,
                      std::span<cugeo_geometry_cudf_program_reference const> refs,
                      std::pmr::vector<WindowFunctionRef>* out) {
  if (op.input1 > refs.size() || op.input2 > refs.size() - op.input1) return false;
  auto const partition = static_cast<std::size_t>(op.input1);
  auto const keys = partition + static_cast<std::size_t>(op.input2);
  std::pmr::set<std::uint64_t> order_ids;
  for (std::size_t i = 0; i < keys; ++i) {
    auto const& ref = refs[i];
    if (ref.kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) return false;
    if (i < partition) {
      if (ref.auxiliary != 0) return false;
      continue;
    }
    auto const direction = static_cast<std::uint32_t>(ref.auxiliary >> 32u);
    auto const nulls = static_cast<std::uint32_t>(ref.auxiliary);
    if ((direction != CUGEO_GEOMETRY_CUDF_SORT_ASCENDING && direction != CUGEO_GEOMETRY_CUDF_SORT_DESCENDING) ||
        (nulls != CUGEO_GEOMETRY_CUDF_NULLS_FIRST && nulls != CUGEO_GEOMETRY_CUDF_NULLS_LAST) ||
        !order_ids.insert(ref.id).second) {
      return false;
    }
  }
  std::pmr::set<std::uint64_t> outputs;
  std::size_t functions = 0;
  for (std::size_t cursor = keys; cursor < refs.size();) {
    auto const& function = refs[cursor++];
    auto const kind = static_cast<std::uint32_t>(function.auxiliary);
    auto const arguments = function.auxiliary >> 32u;
    if (function.kind != CUGEO_GEOMETRY_CUDF_REF_WINDOW ||
        !enum_between(kind, CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, CUGEO_GEOMETRY_CUDF_WINDOW_MAX) ||
        !arguments_admitted(kind, arguments) || function.id == 0 ||
        function.id > UINT32_MAX || !outputs.insert(function.id).second ||
        arguments > refs.size() - cursor) {
      return false;
    }
    for (std::uint64_t i = 0; i < arguments; ++i) {
      auto const& argument = refs[cursor++];
      if (argument.kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE || argument.auxiliary != 0) return false;
    }
    if (out != nullptr) out->push_back({kind, static_cast<std::size_t>(arguments)});
    ++functions;
  }
  return functions > 0;
}

bool window_record_valid(cugeo_geometry_cudf_semantic_record const& record) noexcept {
  auto const unit = record.arguments[1] & 0xffffffffu;
  auto const range_type = record.arguments[1] >> 32u;
  auto const start = record.arguments[2];
  auto const end = record.arguments[4];
  auto const start_rank = bound_rank(start);
  auto const end_rank = bound_rank(end);
  auto const range = unit == CUGEO_GEOMETRY_CUDF_FRAME_RANGE;
  auto const offsets = offset_bound(start) || offset_bound(end);
  // A RANGE offset type exactly when a RANGE bound has an offset; ROWS and
  // GROUPS offsets are int64 counts; a NUMERIC offset is text.
  auto const typed = range && offsets
                         ? enum_between(static_cast<std::uint32_t>(range_type), CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER,
                                        CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL)
                         : range_type == 0;
  auto const numeric = range_type == CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC;
  auto const interval = range && range_type == CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL;
  auto const bound_valid = [&](std::uint64_t bound, std::uint64_t slot, cugeo_geometry_cudf_bytes text) {
    if (!offset_bound(bound)) return slot == 0 && bytes_empty(text);
    if (numeric) return slot == 0 && numeric_offset(text).has_value();
    if (interval) return interval_offset(text).has_value();
    return bytes_empty(text) &&
           (range || slot <= static_cast<std::uint64_t>(INT64_MAX));
  };
  return enum_between(record.tag, CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, CUGEO_GEOMETRY_CUDF_WINDOW_MAX) &&
         (range || unit == CUGEO_GEOMETRY_CUDF_FRAME_ROWS || unit == CUGEO_GEOMETRY_CUDF_FRAME_GROUPS) && start_rank >= 0 &&
         end_rank >= 0 && start_rank != 4 && end_rank != 0 && start_rank <= end_rank && typed &&
         bound_valid(start, record.arguments[3], record.text0) &&
         bound_valid(end, record.arguments[5], record.text1) &&
         (record.tag == CUGEO_GEOMETRY_CUDF_WINDOW_LAG || record.tag == CUGEO_GEOMETRY_CUDF_WINDOW_LEAD ||
          record.arguments[6] == 0) &&
         arguments_admitted(record.tag, record.arguments[7]);
}

void validate_window_records(cugeo_geometry_cudf_program_operation const& operation,
                             std::span<cugeo_geometry_cudf_semantic_record const> inputs,
                             std::span<cugeo_geometry_cudf_semantic_record const> outputs,
                             std::span<cugeo_geometry_cudf_semantic_record const> tail,
                             std::span<cugeo_geometry_cudf_program_reference const> references) {
  std::pmr::vector<WindowFunctionRef> functions;
  if (!window_functions(operation, references, &functions) ||
      outputs.size() < functions.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "window references");
  }
  std::size_t occurrences = 0;
  for (auto const& ref : references) occurrences += ref.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE ? 1 : 0;
  auto const carried = outputs.size() - functions.size();
  if (inputs.size() != carried + occurrences || tail.size() != functions.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "window value shape");
  }
  for (std::size_t i = 0; i < carried; ++i) {
    if (!value_contract_equal(inputs[i], outputs[i])) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "window carried value contract");
    }
  }
  for (std::size_t i = 0; i < functions.size(); ++i) {
    auto const& record = tail[i];
    auto const& output = outputs[carried + i];
    auto const logical = output.arguments[1];
    auto const nullable = output.arguments[2] == 1;
    bool typed = nullable;
    switch (functions[i].kind) {
      case CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER: case CUGEO_GEOMETRY_CUDF_WINDOW_RANK: case CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK:
      case CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS: case CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID:
        typed = logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !nullable;
        break;
      case CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK: case CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST:
        typed = logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && !nullable;
        break;
      case CUGEO_GEOMETRY_CUDF_WINDOW_NTILE:
        typed = logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && nullable;
        break;
      default:
        break;
    }
    if (record.kind != CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION || record.arguments[0] != i ||
        record.tag != functions[i].kind || record.arguments[7] != functions[i].arguments ||
        !typed) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "window function record");
    }
  }
}

}
