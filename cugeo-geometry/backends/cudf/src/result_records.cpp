// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_records.hpp"

#include "api_boundary.hpp"
#include "identity.hpp"
#include "logical_type_contract.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <unordered_map>
#include <unordered_set>

namespace cugeo::geometry::cudf::detail {
namespace {

[[noreturn]] void inconsistent(char const* subject)
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
}

// The SRID a column of field `expected` publishes: the declared one, or the
// rows' for a field whose SRID they decide.
std::int32_t published_srid(ProgramExecutionField const& expected,
                            ResultColumnPublication const& column)
{
  if (!result_srid_from_rows(expected)) {
    if (column.srid != 0) inconsistent("result column SRID");
    return expected.srid;
  }
  if (column.srid < 0) inconsistent("result column SRID");
  return column.srid;
}

bool identity_equal(cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) noexcept
{
  return left.hi == right.hi && left.lo == right.lo;
}

bool identity_zero(cugeo_geometry_cudf_identity value) noexcept
{
  return value.hi == 0 && value.lo == 0;
}

bool digest_equal_local(cugeo_geometry_cudf_digest256 const& left,
                        cugeo_geometry_cudf_digest256 const& right) noexcept
{
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

std::uint64_t type_width(std::uint32_t type, std::uint32_t layout,
                         std::int32_t decimal_precision)
{
  if (layout != CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH || result_offsets_type(type, layout)) {
    inconsistent("result fixed-width column layout");
  }
  if (auto const width = fixed_value_bytes(type, decimal_precision); width != 0) return width;
  if (type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "result Decimal precision");
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "unsupported result column type");
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right)
{
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    inconsistent("result column byte extent");
  }
  return left * right;
}

bool allocation_empty(ResultAllocationView const& value) noexcept
{
  return value.residency == 0 && value.allocation_base == 0 &&
         value.allocation_bytes == 0 && value.owner_key == 0;
}

void validate_extent(std::uintptr_t pointer, std::uint64_t bytes,
                     ResultAllocationView const& allocation,
                     char const* subject)
{
  if (bytes == 0) {
    if (pointer != 0 || !allocation_empty(allocation)) inconsistent(subject);
    return;
  }
  if (pointer == 0 || allocation.allocation_base == 0 ||
      allocation.allocation_bytes == 0 || allocation.owner_key == 0 ||
      allocation.residency != CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA ||
      allocation.allocation_bytes >
        std::numeric_limits<std::uintptr_t>::max() - allocation.allocation_base) {
    inconsistent(subject);
  }
  if (pointer < allocation.allocation_base) inconsistent(subject);
  auto const offset = pointer - allocation.allocation_base;
  if (offset > allocation.allocation_bytes ||
      bytes > allocation.allocation_bytes - offset) {
    inconsistent(subject);
  }
}

bool same_allocation(ResultAllocationRecord const& left,
                     ResultAllocationView const& right) noexcept
{
  return left.residency == right.residency &&
         left.allocation_base == right.allocation_base &&
         left.allocation_bytes == right.allocation_bytes &&
         left.owner_key == right.owner_key;
}

struct IdentityHash final {
  std::size_t operator()(cugeo_geometry_cudf_identity value) const noexcept
  {
    auto hash = static_cast<std::size_t>(value.hi);
    hash ^= static_cast<std::size_t>(value.lo) + 0x9e3779b9u + (hash << 6u) +
            (hash >> 2u);
    return hash;
  }
};

struct IdentityEqual final {
  bool operator()(cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) const noexcept
  {
    return identity_equal(left, right);
  }
};

cugeo_geometry_cudf_identity default_next(void*) noexcept { return next_identity(); }

}

void ResultRecords::restate_srid(std::size_t index, std::int32_t srid)
{
  if (index >= columns_.size() || srid < 0) inconsistent("restated result column SRID");
  columns_[index].srid = srid;
}

std::span<std::uint8_t const> ResultRecords::text(ResultTextRange range) const noexcept
{
  if (range.offset > text_.size() || range.size > text_.size() - range.offset ||
      range.size == 0) {
    return {};
  }
  return {text_.data() + range.offset, range.size};
}

std::unique_ptr<ResultRecords> build_result_records(
  ProgramExecutionSchema const& schema, ResultPlan const& plan,
  ResultPublication const& publication, std::pmr::memory_resource* resource,
  ResultIdentityOps const& identities)
{
  if (resource == nullptr || identities.next == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "result publication input");
  }
  if (publication.storage != ResultStorageKind::borrowed_projection &&
      publication.storage != ResultStorageKind::owned_columns) {
    inconsistent("result storage kind");
  }
  if (publication.shape != plan.shape() || publication.shape != schema.result().shape ||
      publication.row_count != plan.row_count()) {
    inconsistent("result shape");
  }
  if (publication.shape == CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR) {
    if (publication.row_count != 1 || publication.columns.size() != 1) {
      inconsistent("scalar result shape");
    }
  } else if (publication.shape == CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR) {
    if (publication.columns.size() != 1) inconsistent("vector result shape");
  } else if (publication.shape != CUGEO_GEOMETRY_CUDF_SHAPE_RELATION) {
    inconsistent("result shape kind");
  }
  if (publication.columns.size() != plan.outputs().size() ||
      publication.columns.size() != schema.result_fields().size()) {
    inconsistent("result column count");
  }
  if (      publication.contract.algorithm != CUGEO_GEOMETRY_CUDF_DIGEST_SHA256 ||
      !digest_equal_local(publication.contract.result_contract,
                          plan.result_contract_digest()) ||
      !digest_equal_local(publication.contract.result_contract,
                          schema.result_contract_digest()) ||
      !digest_equal_local(publication.contract.physical_program_seal,
                          plan.physical_program_seal()) ||
      !digest_equal_local(publication.contract.physical_program_seal,
                          schema.physical_program_seal())) {
    inconsistent("result contract identity");
  }
  if (identity_zero(publication.result_version) ||
      identity_zero(publication.result_owner) ||
      identity_zero(publication.row_domain_version) ||
      identity_zero(publication.row_domain_owner)) {
    inconsistent("result identity");
  }
  if (!identity_equal(publication.row_domain_version, plan.row_domain_version()) ||
      !identity_equal(publication.row_domain_owner, plan.row_domain_owner())) {
    inconsistent("result row-domain authority");
  }

  auto records = std::unique_ptr<ResultRecords>(new ResultRecords(resource));
  records->storage_ = publication.storage;
  if (publication.columns.size() >
      (std::numeric_limits<std::size_t>::max() - 4) / 2) {
    inconsistent("result column capacity");
  }
  records->columns_.reserve(publication.columns.size());
  records->allocations_.reserve(publication.columns.size() * 4);

  std::pmr::unordered_map<std::uintptr_t, std::size_t> allocation_by_base(resource);
  allocation_by_base.reserve(publication.columns.size() * 4);
  std::pmr::unordered_set<cugeo_geometry_cudf_identity, IdentityHash, IdentityEqual> used_identities(
    0, IdentityHash{}, IdentityEqual{}, resource);
  used_identities.reserve(publication.columns.size() * 2 + 4);
  used_identities.insert(publication.result_version);
  used_identities.insert(publication.result_owner);
  used_identities.insert(publication.row_domain_version);
  used_identities.insert(publication.row_domain_owner);

  auto record_allocation = [&](ResultAllocationView const& allocation) {
    if (allocation_empty(allocation)) return std::numeric_limits<std::size_t>::max();
    auto found = allocation_by_base.find(allocation.allocation_base);
    if (found != allocation_by_base.end()) {
      if (!same_allocation(records->allocations_[found->second], allocation)) {
        inconsistent("conflicting result allocation evidence");
      }
      return found->second;
    }
    auto const index = records->allocations_.size();
    records->allocations_.push_back({allocation.residency,
                                     allocation.allocation_base,
                                     allocation.allocation_bytes,
                                     allocation.owner_key});
    allocation_by_base.emplace(allocation.allocation_base, index);
    return index;
  };

  for (std::size_t ordinal = 0; ordinal < publication.columns.size(); ++ordinal) {
    auto const& expected = schema.result_fields()[ordinal];
    auto const& mapping = plan.outputs()[ordinal];
    auto const& column = publication.columns[ordinal];
    auto const expected_name = schema.text(expected.name);
    if (mapping.result_field_ordinal != ordinal ||
        mapping.result_field_id != expected.field_id ||
        mapping.logical_type != expected.logical_type ||
        mapping.nullable != expected.nullable || mapping.layout != expected.layout ||
        column.read_index != mapping.read_index ||
        column.input_index != mapping.input_index ||
        column.source_field_offset != mapping.source_field_offset ||
        column.table_field_ordinal != mapping.table_field_ordinal ||
        column.source_field_id != mapping.source_field_id ||
        column.field_id != expected.field_id ||
        column.logical_type != expected.logical_type ||
        column.nullable != expected.nullable ||
        !published_layout_admitted(expected.layout, column.layout) ||
        column.row_count != publication.row_count ||
        column.field_name.size != expected_name.size() ||
        (expected_name.size() != 0 &&
         (column.field_name.data == nullptr ||
          std::memcmp(column.field_name.data, expected_name.data(),
                      expected_name.size()) != 0))) {
      inconsistent("result column contract");
    }
    if (column.element_offset != 0) inconsistent("result column offset");
    if (column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
            ? !(expected.geometry_type == 0 ? geoarrow_type_valid(column.geometry_type)
                                            : column.geometry_type == expected.geometry_type)
            : column.geometry_type != 0) {
      inconsistent("result geometry type");
    }
    if (column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
      if (!result_layout_admitted(column.logical_type, column.layout) ||
          column.text_offsets != 0 || column.text_offsets_bytes != 0 ||
          !allocation_empty(column.text_offsets_allocation) || column.text_chars != 0 ||
          column.text_chars_bytes != 0 || !allocation_empty(column.text_chars_allocation)) {
        inconsistent("result GeoArrow layout");
      }
      validate_extent(column.values, column.values_bytes, column.values_allocation,
                      "result GeoArrow allocation");
    } else if (result_offsets_type(column.logical_type, column.layout)) {
      if (!result_layout_admitted(column.logical_type, column.layout) ||
          column.values != 0 ||
          column.values_bytes != 0 || !allocation_empty(column.values_allocation)) {
        inconsistent("result text layout");
      }
      if (publication.row_count == std::numeric_limits<std::uint64_t>::max()) {
        inconsistent("result text row extent");
      }
      auto const offsets_bytes = checked_multiply(
          publication.row_count + 1, sizeof(std::int64_t));
      if (column.text_offsets_bytes != offsets_bytes ||
          column.text_chars_bytes >
              static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        inconsistent("result text extent");
      }
      validate_extent(column.text_offsets, column.text_offsets_bytes,
                      column.text_offsets_allocation,
                      "result text offsets allocation");
      validate_extent(column.text_chars, column.text_chars_bytes,
                      column.text_chars_allocation,
                      "result text chars allocation");
    } else {
      if (column.text_offsets != 0 || column.text_offsets_bytes != 0 ||
          !allocation_empty(column.text_offsets_allocation) ||
          column.text_chars != 0 || column.text_chars_bytes != 0 ||
          !allocation_empty(column.text_chars_allocation)) {
        inconsistent("fixed-width result text storage");
      }
      auto const values_bytes = checked_multiply(
        publication.row_count,
        type_width(column.logical_type, column.layout,
                   expected.decimal_precision));
      if (column.values_bytes != values_bytes) inconsistent("result values extent");
      validate_extent(column.values, column.values_bytes, column.values_allocation,
                      "result values allocation");
    }

    std::uint64_t validity_bytes{};
    if (column.validity_encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) {
      if (column.validity != 0 || column.validity_bytes != 0 ||
          column.validity_bit_offset != 0 ||
          !allocation_empty(column.validity_allocation)) {
        inconsistent("all-valid result validity");
      }
    } else if (column.validity_encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0 &&
               column.nullable != 0) {
      validity_bytes = publication.row_count / 8 +
                       (publication.row_count % 8 == 0 ? 0 : 1);
      if (column.validity_bytes != validity_bytes ||
          column.validity_bit_offset != 0) {
        inconsistent("result validity extent");
      }
      validate_extent(column.validity, column.validity_bytes,
                      column.validity_allocation, "result validity allocation");
    } else {
      inconsistent("result validity encoding");
    }

    ResultTextRange name{records->text_.size(), expected_name.size()};
    records->text_.insert(records->text_.end(), expected_name.begin(),
                          expected_name.end());
    auto const version = identities.next(identities.state);
    auto const owner = identities.next(identities.state);
    if (identity_zero(version) || identity_zero(owner) ||
        !used_identities.insert(version).second ||
        !used_identities.insert(owner).second) {
      inconsistent("fresh result column identity");
    }
    records->columns_.push_back(
      {column.read_index, column.input_index, column.source_field_offset,
       column.table_field_ordinal, column.source_field_id, column.field_id,
       column.logical_type, column.nullable, column.layout,
       name, column.row_count, column.values, column.values_bytes,
       record_allocation(column.values_allocation),
       column.validity_encoding,
       column.validity, column.validity_bytes,
       record_allocation(column.validity_allocation), version, owner,
       column.text_offsets, column.text_offsets_bytes,
       record_allocation(column.text_offsets_allocation),
       column.text_chars, column.text_chars_bytes,
       record_allocation(column.text_chars_allocation),
       expected.decimal_precision, expected.decimal_scale, expected.time_unit,
       expected.timestamp_adjusted_to_utc, expected.type_digest, column.geometry_type,
       published_srid(expected, column), expected.geometry_crs_state,
       expected.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB ? expected.geometry_type : 0u});
  }

  // Separate allocations may not overlap. Exact aliases were deduplicated by
  // base above; this catches conflicting interior-base descriptions.
  std::pmr::vector<std::size_t> order(resource);
  order.reserve(records->allocations_.size());
  for (std::size_t index = 0; index < records->allocations_.size(); ++index) {
    order.push_back(index);
  }
  std::sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
    return records->allocations_[left].allocation_base <
           records->allocations_[right].allocation_base;
  });
  for (std::size_t index = 1; index < order.size(); ++index) {
    auto const& previous = records->allocations_[order[index - 1]];
    auto const& current = records->allocations_[order[index]];
    if (current.allocation_base - previous.allocation_base <
        previous.allocation_bytes) {
      inconsistent("overlapping result allocation evidence");
    }
  }

  std::uint64_t device_bytes{};
  std::uint64_t host_bytes{};
  for (auto const& allocation : records->allocations_) {
    auto& total = allocation.residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA ? device_bytes
                                                               : host_bytes;
    if (allocation.allocation_bytes >
        std::numeric_limits<std::uint64_t>::max() - total) {
      inconsistent("result allocation total");
    }
    total += allocation.allocation_bytes;
  }

  records->info_.struct_size = sizeof(cugeo_geometry_cudf_result_info);
  records->info_.shape = publication.shape;
  records->info_.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
  records->info_.row_count = publication.row_count;
  records->info_.column_count = publication.columns.size();
  records->info_.contract = publication.contract;
  records->info_.result_version = publication.result_version;
  records->info_.result_owner = publication.result_owner;
  records->info_.row_domain_version = publication.row_domain_version;
  records->info_.row_domain_owner = publication.row_domain_owner;
  records->info_.retained_device_bytes = device_bytes;
  records->info_.retained_host_bytes = host_bytes;
  return records;
}

ResultIdentityOps default_result_identity_ops() noexcept
{
  return {default_next, nullptr};
}

}
