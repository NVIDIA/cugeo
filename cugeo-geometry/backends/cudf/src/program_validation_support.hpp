// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "program_records.hpp"

#include "checked.hpp"
#include "logical_type_contract.hpp"

#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail::program_validation {

template <class T>
std::span<T const> records(T const* pointer, std::uint64_t count, char const* subject) {
  std::size_t size{};
  if (!to_size(count, size)) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  if ((size == 0) != (pointer == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, subject);
  }
  return {pointer, size};
}

void require_reserved(std::uint64_t const* values, std::size_t count, char const* subject);
void require_digest(cugeo_geometry_cudf_digest256 const& digest, char const* subject);
void add_text(std::size_t& total, cugeo_geometry_cudf_bytes bytes, std::uint64_t individual_limit,
              char const* subject);
bool enum_between(std::uint32_t value, std::uint32_t first, std::uint32_t last) noexcept;
bool args_zero(cugeo_geometry_cudf_semantic_record const& record, std::size_t first = 0) noexcept;
cugeo_geometry_cudf_digest256 digest_from_words_le(std::uint64_t const* words) noexcept;
cugeo_geometry_cudf_digest256 read_source_contract_digest(std::uint64_t shape,
                                            cugeo_geometry_cudf_bytes input,
                                            cugeo_geometry_cudf_bytes row_domain) noexcept;
bool bytes_equal(cugeo_geometry_cudf_bytes bytes, char const* literal) noexcept;
bool bytes_empty(cugeo_geometry_cudf_bytes bytes) noexcept;
bool bytes_equal(cugeo_geometry_cudf_bytes left, cugeo_geometry_cudf_bytes right) noexcept;
bool bytes_equal(cugeo_geometry_cudf_bytes bytes, cugeo_geometry_cudf_digest256 const& digest) noexcept;
bool lower_hex_digest(cugeo_geometry_cudf_bytes bytes) noexcept;
cugeo_geometry_cudf_digest256 digest_from_lower_hex(cugeo_geometry_cudf_bytes bytes) noexcept;
bool ordinate_argument_is_planar_point(std::span<cugeo_geometry_cudf_semantic_record const> records);
void validate_logical_type_metadata(
    std::uint32_t logical_type, std::int32_t decimal_precision,
    std::int32_t decimal_scale, std::uint32_t time_unit,
    std::uint32_t timestamp_adjusted_to_utc,
    cugeo_geometry_cudf_digest256 const& type_digest, std::uint32_t nullable,
    bool allow_empty, char const* subject);
bool logical_type_layout_valid(std::uint32_t logical_type,
                               std::uint32_t layout) noexcept;
bool value_contract_equal(cugeo_geometry_cudf_semantic_record const& left,
                          cugeo_geometry_cudf_semantic_record const& right) noexcept;
bool operation_value_contract_equal(cugeo_geometry_cudf_program_operation const& operation,
                                    cugeo_geometry_cudf_semantic_record const& value) noexcept;

// program_validation_calls.cpp
bool pair_policy_valid(cugeo_geometry_cudf_semantic_record const& domain,
                       cugeo_geometry_cudf_semantic_record const& policy) noexcept;
bool capability_cross_valid(cugeo_geometry_cudf_program_operation const& operation,
                            cugeo_geometry_cudf_semantic_record const& capability) noexcept;
bool value_equal(cugeo_geometry_cudf_semantic_record const& left,
                 cugeo_geometry_cudf_semantic_record const& right) noexcept;
bool call_value_types_valid(cugeo_geometry_cudf_program_operation const& operation,
                            std::span<cugeo_geometry_cudf_semantic_record const> inputs) noexcept;
void validate_operation_semantic(cugeo_geometry_cudf_program_operation const& operation);

// program_validation_records.cpp
void validate_operation_records(cugeo_geometry_cudf_program_operation const& operation,
                                std::span<cugeo_geometry_cudf_semantic_record const> records,
                                std::span<cugeo_geometry_cudf_program_reference const> references);
void validate_semantic(cugeo_geometry_cudf_semantic_record const& record, std::size_t& text_total);

// program_validation_demands.cpp: binds every demand term of a descriptor
// whose records, stage partitions and terms are otherwise valid;
// CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT for a term that does not bind.
void bind_demands(cugeo_geometry_cudf_program_desc const& descriptor, std::pmr::memory_resource* resource);

// program_validation_window.cpp
struct WindowFunctionRef final {
  std::uint32_t kind{};       // CUGEO_GEOMETRY_CUDF_WINDOW_*
  std::size_t arguments{};    // argument references after its CUGEO_GEOMETRY_CUDF_REF_WINDOW
};
// Whether `refs` are a WINDOW's partition keys, ordering keys and then its
// functions (each a CUGEO_GEOMETRY_CUDF_REF_WINDOW and its argument occurrences); fills
// `out` (when given) with the functions in order.
bool window_functions(cugeo_geometry_cudf_program_operation const& op,
                      std::span<cugeo_geometry_cudf_program_reference const> refs,
                      std::pmr::vector<WindowFunctionRef>* out = nullptr);
bool window_record_valid(cugeo_geometry_cudf_semantic_record const& record) noexcept;
void validate_window_records(cugeo_geometry_cudf_program_operation const& operation,
                             std::span<cugeo_geometry_cudf_semantic_record const> inputs,
                             std::span<cugeo_geometry_cudf_semantic_record const> outputs,
                             std::span<cugeo_geometry_cudf_semantic_record const> tail,
                             std::span<cugeo_geometry_cudf_program_reference const> references);

}
