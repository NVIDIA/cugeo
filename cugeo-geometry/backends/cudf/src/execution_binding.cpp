// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "execution_binding.hpp"

#include "api_boundary.hpp"
#include "process_identity.hpp"
#include "geometry_literal_contract.hpp"
#include "geometry_occurrences.hpp"
#include "logical_type_contract.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

bool identity_equal(cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) noexcept {
  return left.hi == right.hi && left.lo == right.lo;
}

bool bytes_equal(std::span<std::uint8_t const> left,
                 std::span<std::uint8_t const> right) noexcept {
  return left.size() == right.size() &&
         (left.empty() || std::equal(left.begin(), left.end(), right.begin()));
}

std::span<std::uint8_t const> bytes(cugeo_geometry_cudf_bytes value) noexcept {
  if (value.size == 0) return {};
  return {value.data, static_cast<std::size_t>(value.size)};
}

std::span<std::uint8_t const> table_text(TablePreflight const& table,
                                         TableTextIndex range) noexcept {
  if (range.offset > table.text.size() ||
      range.size > table.text.size() - range.offset || range.size == 0) {
    return {};
  }
  return {table.text.data() + range.offset, range.size};
}

bool digest_equal_local(cugeo_geometry_cudf_digest256 const& left,
                        cugeo_geometry_cudf_digest256 const& right) noexcept {
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

void require_count_and_pointer(std::uint64_t count, void const* pointer,
                               char const* subject) {
  if (count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  }
  if ((count == 0) != (pointer == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, subject);
  }
}

struct RetainRollback final {
  cugeo_geometry_cudf_program* program{};
  std::pmr::vector<cugeo_geometry_cudf_table*> tables;
  std::pmr::set<cugeo_geometry_cudf_table*> seen;
  std::pmr::vector<cugeo_geometry_cudf_external_owner*> owners;
  bool armed{true};

  RetainRollback(cugeo_geometry_cudf_program* retained_program,
                 std::pmr::memory_resource* resource)
      : program(retained_program), tables(resource), seen(resource), owners(resource) {}
  RetainRollback(RetainRollback const&) = delete;
  RetainRollback& operator=(RetainRollback const&) = delete;
  ~RetainRollback() noexcept {
    if (!armed) return;
    for (auto found = tables.rbegin(); found != tables.rend(); ++found) {
      release_table(*found);
    }
    for (auto* owner : owners) release_external_owner(owner);
    if (program != nullptr) program->release();
  }

  void retain(cugeo_geometry_cudf_table* table) {
    auto [position, inserted] = seen.insert(table);
    if (!inserted) return;
    retain_table(table);
    try {
      tables.push_back(table);
    } catch (...) {
      release_table(table);
      seen.erase(position);
      throw;
    }
  }
};

void validate_execute_header(cugeo_geometry_cudf_execute_desc const& descriptor) {
  require_header(descriptor, "execute descriptor ABI");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "execute descriptor reserved");
  }
  require_count_and_pointer(descriptor.input_count, descriptor.inputs,
                            "execution input array");
  require_count_and_pointer(descriptor.envelope_count, descriptor.envelopes,
                            "execution envelope array");
  require_count_and_pointer(descriptor.parameter_count, descriptor.parameters,
                            "execution parameter array");
}

void validate_execution_inputs(cugeo_geometry_cudf_execute_desc const& descriptor,
                               std::pmr::vector<std::size_t>& caller_order) {
  caller_order.resize(static_cast<std::size_t>(descriptor.input_count));
  std::iota(caller_order.begin(), caller_order.end(), std::size_t{0});
  for (std::size_t index = 0; index < caller_order.size(); ++index) {
    auto const& input = descriptor.inputs[index];
    require_header(input, "execution input ABI");
    if (!reserved_zero(input.reserved, std::size(input.reserved))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "execution input reserved");
    }
    require_bytes(input.input_id, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, true,
                  "execution input ID");
    if (input.table == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null execution input table");
    }
  }

  std::sort(caller_order.begin(), caller_order.end(), [&](auto left, auto right) {
    return descriptor.inputs[left].read_id < descriptor.inputs[right].read_id;
  });
  for (std::size_t index = 1; index < caller_order.size(); ++index) {
    if (descriptor.inputs[caller_order[index - 1]].read_id ==
        descriptor.inputs[caller_order[index]].read_id) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate execution Read");
    }
  }
}

cugeo_geometry_cudf_execution_input const* find_caller_input(
    cugeo_geometry_cudf_execute_desc const& descriptor,
    std::span<std::size_t const> caller_order, std::uint64_t read_id) noexcept {
  auto found = std::lower_bound(
      caller_order.begin(), caller_order.end(), read_id,
      [&](std::size_t index, std::uint64_t sought) {
        return descriptor.inputs[index].read_id < sought;
      });
  if (found == caller_order.end() || descriptor.inputs[*found].read_id != read_id) {
    return nullptr;
  }
  return descriptor.inputs + *found;
}

void validate_geometry_evidence(GeometryPreflight const& geometry,
                                TablePreflight const& table,
                                std::size_t ordinal,
                                BindingNativeOps const& native_ops,
                                void const* native_state) {
  VerifiedGeometryFacts facts{};
  if (native_ops.geometry_evidence == nullptr ||
      !native_ops.geometry_evidence(native_state, ordinal, &facts)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native geometry ordinal");
  }
  if (facts.geometry_ordinal != ordinal || facts.field_id != geometry.field_id ||
      facts.logical_type != geometry.logical_type ||
      facts.nullable != geometry.nullable || facts.layout != geometry.layout ||
      !digest_equal_local(facts.type_digest, geometry.type_digest) ||
      facts.srid != geometry.srid || facts.rows != geometry.row_count ||
      facts.provider_object_kind != geometry.provider_object_kind ||
      facts.provider_object_version != geometry.provider_object_version ||
      !digest_equal_local(facts.provider_identity, geometry.provider_identity) ||
      !digest_equal_local(facts.qualification_identity,
                          geometry.qualification_identity) ||
      !identity_equal(facts.geometry_version, geometry.geometry_version) ||
      !identity_equal(facts.geometry_owner, geometry.geometry_owner) ||
      !identity_equal(facts.row_domain_version, geometry.row_domain_version) ||
      !identity_equal(facts.row_domain_owner, geometry.row_domain_owner) ||
      facts.storage_owner_handle != geometry.storage_owner_handle ||
      facts.rows != table.row_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "verified geometry evidence");
  }
  auto const type = supported_input_geometry_type(geometry.type_digest, geometry.srid,
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT | kCugeoGeometryCudaRegionFamilies | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
      geometry.logical_type, geometry_axes_mask(geometry.axes));
  if (!type || (facts.per_value_srid && (!type->unknown_crs || facts.srid!=0))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,"geometry label guarantee differs from observed storage");
  }
  if (facts.normalized_family_mask != geometry.family_mask ||
      facts.normalized_axes != geometry.axes || facts.srid != geometry.srid) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "verified geometry normalized evidence");
  }
  if (facts.rows == 0) {
    if ((facts.observed_family_mask != 0 &&
         facts.observed_family_mask != geometry.family_mask) ||
        (facts.observed_axes != 0 && facts.observed_axes != geometry.axes)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "zero-row geometry observed evidence");
    }
  } else if (facts.observed_family_mask != geometry.family_mask ||
             facts.observed_axes != geometry.axes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "nonempty geometry observed evidence");
  }
}

// Which form of a source field a binding validates: the program's declared
// type, or (for a Binary WKB field) the geometry a source adapter decoded.
enum class SourceForm : std::uint8_t { declared, decoded };

TableFieldIndexEntry const* table_entry(TablePreflight const& table,
                                        std::uint32_t field_id) {
  auto found = table.field_index.find(field_id);
  return found == table.field_index.end() ? nullptr : &found->second;
}

BoundFieldMapping validate_field(
    ProgramBindingField const& expected, std::uint32_t output_field_id,
    std::span<std::uint8_t const> expected_name,
    TablePreflight const& table, BindingNativeOps const& native_ops,
    void const* native_state, SourceForm form = SourceForm::declared) {
  auto const* found = table_entry(table, expected.field_id);
  if (found == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "required source field missing");
  }
  auto const expected_geometry = expected.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
                                 expected.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;
  auto const adapter_wkb = form == SourceForm::decoded;
  if (adapter_wkb && expected.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "decoded form of a non-Binary field");
  }
  auto entry = *found;
  if (!adapter_wkb && !expected_geometry && entry.geometry &&
      entry.wkb_source != kNoWkbSource) {
    entry = {false, entry.wkb_source};
  }
  auto const actual_kind = entry.geometry ? BoundFieldKind::geometry
                                          : BoundFieldKind::ordinary;
  if (adapter_wkb ? actual_kind != BoundFieldKind::geometry
                  : (actual_kind == BoundFieldKind::geometry) != expected_geometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "source field storage kind");
  }
  if (actual_kind == BoundFieldKind::ordinary) {
    if (entry.ordinal >= table.columns.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ordinary field ordinal");
    }
    auto const& column = table.columns[entry.ordinal];
    if (column.logical_type != expected.logical_type ||
        column.decimal_precision != expected.decimal_precision ||
        column.decimal_scale != expected.decimal_scale ||
        column.time_unit != expected.time_unit ||
        column.timestamp_adjusted_to_utc !=
            expected.timestamp_adjusted_to_utc ||
        column.layout != expected.layout ||
        !digest_equal_local(column.type_digest, expected.type_digest) ||
        expected.layout != ordinary_layout(expected.logical_type)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "ordinary source type or layout");
    }
    if (!bytes_equal(table_text(table, column.field_name), expected_name)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "ordinary source field name");
    }
    // The type digest is exactly the canonical digest of the declared tuple;
    // an opaque or unknown value type has no native column representation.
    if (!canonical_value_type_digest_equal(
            expected.logical_type, expected.decimal_precision,
            expected.decimal_scale, expected.time_unit,
            expected.timestamp_adjusted_to_utc, expected.nullable,
            expected.type_digest)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "ordinary source type digest is not canonical");
    }
    if (column.nullable != (expected.nullable != 0)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
                        "ordinary source nullability");
    }
    if (native_ops.ordinary_coherent == nullptr ||
        !native_ops.ordinary_coherent(native_state, entry.ordinal, column)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native ordinary ordinal");
    }
    BoundFieldMapping mapping{actual_kind, entry.ordinal, expected.field_id,
                              output_field_id, BoundFieldFulfillment::direct};
    mapping.wkb_declared_family_mask = column.wkb_declared_family_mask;
    return mapping;
  }

  if (entry.ordinal >= table.geometries.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry field ordinal");
  }
  auto const& geometry = table.geometries[entry.ordinal];
  auto const expected_logical_type =
      adapter_wkb ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                  : expected.logical_type;
  auto const expected_layout =
      adapter_wkb ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR)
                  : expected.layout;
  if (geometry.logical_type != expected_logical_type ||
      geometry.layout != expected_layout) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "geometry source type or layout");
  }
  if (!adapter_wkb && !spatial_logical_type(expected.logical_type) &&
      geometry.rejection_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "rejected rows require a typed Geometry or decoded Binary field");
  }
  if (!bytes_equal(table_text(table, geometry.field_name), expected_name)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "geometry source field name");
  }
  // A decoded sidecar refines declared families and axes; every other
  // canonical fact remains exact, including CRS, emptiness and nullability.
  auto const narrowed =
      !adapter_wkb && !digest_equal_local(geometry.type_digest, expected.type_digest);
  if (narrowed) {
    auto const may_be_empty = (expected.geometry_flags & 1) != 0;
    auto const unknown_crs = (expected.geometry_flags & 2) != 0;
    auto const axes_mask = static_cast<std::uint32_t>(expected.geometry_flags >> CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT);
    auto const declared = canonical_geometry_type_digest(
        expected.geometry_family_mask, axes_mask, may_be_empty, expected.nullable != 0,
        expected.geometry_srid, unknown_crs, expected_logical_type);
    auto const decoded = canonical_geometry_type_digest(
        geometry.family_mask, geometry_axes_mask(geometry.axes), may_be_empty, expected.nullable != 0,
        expected.geometry_srid, unknown_crs, expected_logical_type);
    if (!declared.has_value() || !digest_equal_local(*declared, expected.type_digest) ||
        (geometry_axes_mask(geometry.axes) & ~axes_mask) != 0 ||
        (geometry.family_mask & ~expected.geometry_family_mask) != 0 ||
        !decoded.has_value() || !digest_equal_local(*decoded, geometry.type_digest)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "geometry source type digest");
    }
  }
  // The digest encodes the declared spatial meaning, axes, CRS and families.
  auto const type = supported_input_geometry_type(
      adapter_wkb || narrowed ? geometry.type_digest : expected.type_digest,
      adapter_wkb ? geometry.srid : expected.geometry_srid,
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT | kCugeoGeometryCudaRegionFamilies | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
      expected_logical_type, geometry_axes_mask(geometry.axes));
  if (!type.has_value() ||
      (!adapter_wkb && ((!narrowed && expected.geometry_family_mask != type->family_mask) ||
                        (expected.geometry_flags & 1) == 0))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "geometry source type does not match its axes and CRS");
  }
  if (!spatial_logical_type(expected_logical_type) ||
      type->nullable != (expected.nullable != 0) ||
      expected_layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "geometry source type tuple");
  }
  if (geometry.family_mask != type->family_mask ||
      (!adapter_wkb && !type->unknown_crs && geometry.srid != expected.geometry_srid)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "geometry source type facts");
  }
  if (geometry.nullable != (expected.nullable != 0)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
                      "geometry source nullability");
  }
  validate_geometry_evidence(geometry, table, entry.ordinal, native_ops,
                             native_state);
  return {actual_kind,
          entry.ordinal,
          expected.field_id,
          output_field_id,
          adapter_wkb ? BoundFieldFulfillment::source_adapter_wkb_decode
                      : BoundFieldFulfillment::direct,
          0,
          geometry.family_mask,
          geometry.axes,
          geometry.srid};
}

std::string field_subject(ProgramBindingSchema const& schema,
                          ProgramBindingField const& field,
                          std::span<std::uint8_t const> input_id) {
  auto const name = schema.text(field.name);
  return "source field " + std::string(name.begin(), name.end()) + " of input " +
         std::string(input_id.begin(), input_id.end());
}

// The forms of one Binary source field its Read needs, validated against
// the forms the table carries.
struct SourceForms final {
  std::optional<BoundFieldMapping> declared;
  std::optional<BoundFieldMapping> decoded;
};

SourceForms validate_wkb_field(ProgramBindingSchema const& schema,
                               ProgramBindingField const& expected,
                               std::span<std::uint8_t const> input_id,
                               bool raw, bool decoded, bool emptiness,
                               TablePreflight const& table,
                               BindingNativeOps const& native_ops,
                               void const* native_state) {
  auto const name = schema.text(expected.name);
  auto validate = [&](SourceForm form) {
    return validate_field(expected, 0, name, table, native_ops, native_state, form);
  };
  auto const* entry = table_entry(table, expected.field_id);
  if (entry == nullptr) return {validate(SourceForm::declared), std::nullopt};
  auto const has_geometry = entry->geometry;
  auto const has_wkb = !entry->geometry || entry->wkb_source != kNoWkbSource;
  // An emptiness-only Read takes the WKB when the input carries it, else
  // the decoded geometry.
  auto const raw_form = raw || (emptiness && has_wkb);
  decoded = decoded || (emptiness && !has_wkb);
  if (decoded && !has_geometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      field_subject(schema, expected, input_id) +
                          " is decoded by a Read, but the input carries no "
                          "decoded geometry for it");
  }
  if (raw && !has_wkb) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      field_subject(schema, expected, input_id) +
                          " is read as raw WKB, but the input carries only its "
                          "decoded geometry");
  }
  SourceForms result;
  if (raw_form || (!decoded && has_wkb)) result.declared = validate(SourceForm::declared);
  if (decoded || (!raw_form && !has_wkb)) result.decoded = validate(SourceForm::decoded);
  return result;
}

}

bool ExactWkbDecodeOccurrences::contains(
    std::uint64_t occurrence_id) const noexcept {
  if (count > ids.size()) return false;
  return std::find(ids.begin(), ids.begin() + count, occurrence_id) !=
         ids.begin() + count;
}

bool BoundFieldMapping::fulfills_occurrence(
    std::uint64_t occurrence_id) const noexcept {
  return fulfillment_occurrence_count <= fulfillment_occurrence_ids.size() &&
         fulfillment == BoundFieldFulfillment::source_adapter_wkb_decode &&
         std::find(fulfillment_occurrence_ids.begin(),
                   fulfillment_occurrence_ids.begin() +
                       fulfillment_occurrence_count,
                   occurrence_id) !=
             fulfillment_occurrence_ids.begin() + fulfillment_occurrence_count;
}

ProgramTableBinding::~ProgramTableBinding() noexcept {
  if (!owns_retains_) return;
  release_tables();
  if (program_ != nullptr) program_->release();
}

void ProgramTableBinding::release_tables() noexcept {
  if (owns_retains_) {
    for (auto* owner : occurrence_owners_) release_external_owner(owner);
    for (auto found = retained_tables_.rbegin(); found != retained_tables_.rend();
         ++found) {
      release_table(*found);
    }
  }
  occurrence_owners_.clear();
  occurrences_.clear();
  retained_tables_.clear();
  inputs_.clear();
  reads_.clear();
  fields_.clear();
}

std::span<BoundFieldMapping const> ProgramTableBinding::fields_for_read(
    std::size_t read_index) const noexcept {
  if (read_index >= reads_.size()) return {};
  auto const& read = reads_[read_index];
  if (read.field_offset > fields_.size() ||
      read.field_count > fields_.size() - read.field_offset ||
      read.field_count == 0) {
    return {};
  }
  return {fields_.data() + read.field_offset, read.field_count};
}

std::unique_ptr<ProgramTableBinding> bind_program_tables(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const& descriptor, std::pmr::memory_resource* resource,
    BindingNativeOps const& native_ops, ProgramBindingSchema const& schema,
    WkbDecodeProof const& proof) {
  if (context == nullptr || program == nullptr || resource == nullptr ||
      proof.read_mapping == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null program binding input");
  }
  auto const process = current_process_id();
  if (context->creator_pid() != process || program->creator_pid() != process) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "program binding process");
  }
  if (program->context() != context) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "program binding context");
  }
  program->retain();
  RetainRollback rollback(program, resource);

  std::pmr::vector<std::size_t> caller_order(resource);
  validate_execute_header(descriptor);
  if (!identity_equal(descriptor.expected_program_identity,
                      program->info().program_identity)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_STALE_DATA, "expected program identity");
  }

  validate_execution_inputs(descriptor, caller_order);
  if (descriptor.input_count != schema.inputs().size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "execution input inventory");
  }

  auto result = std::unique_ptr<ProgramTableBinding>(
      new ProgramTableBinding(resource));
  result->inputs_.reserve(schema.inputs().size());
  rollback.tables.reserve(schema.inputs().size());
  std::pmr::vector<std::size_t> input_field_offsets(resource);
  input_field_offsets.resize(schema.inputs().size() + 1);
  std::size_t source_field_count{};
  for (std::size_t input_index = 0; input_index < schema.inputs().size();
       ++input_index) {
    auto const count = schema.fields_for_input(input_index).size();
    if (count > std::numeric_limits<std::size_t>::max() - source_field_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "binding source field count");
    }
    input_field_offsets[input_index] = source_field_count;
    source_field_count += count;
  }
  input_field_offsets[schema.inputs().size()] = source_field_count;

  // Each Read mapping's use of a Binary source field, and per source field
  // whether any Read reads it raw or decoded.
  std::size_t mapping_count{};
  for (auto const& read : schema.reads()) {
    if (read.field_count > std::numeric_limits<std::size_t>::max() - mapping_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "binding mapping count");
    }
    mapping_count += read.field_count;
  }
  std::pmr::vector<WkbFieldDemand> demands(mapping_count, resource);
  std::pmr::vector<std::uint8_t> raw_use(source_field_count, 0, resource);
  std::pmr::vector<std::uint8_t> decoded_use(source_field_count, 0, resource);
  std::pmr::vector<std::uint8_t> emptiness_use(source_field_count, 0, resource);
  for (std::size_t read_index = 0, mapping = 0; read_index < schema.reads().size();
       ++read_index) {
    auto const& read = schema.reads()[read_index];
    if (read.input_index >= schema.inputs().size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Read input index");
    }
    auto const sources = schema.fields_for_input(read.input_index);
    auto const mappings = schema.fields_for_read(read_index);
    if (mappings.size() != read.field_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Read mapping span");
    }
    for (std::size_t mapping_index = 0; mapping_index < mappings.size();
         ++mapping_index, ++mapping) {
      auto const offset = mappings[mapping_index].source_field_offset;
      if (offset >= sources.size()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Read source field mapping");
      }
      if (sources[offset].logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY) continue;
      auto const demand = proof.read_mapping(proof.state, read_index, mapping_index);
      if ((demand.use == WkbFieldUse::decoded || demand.use == WkbFieldUse::prefer_wkb) &&
          (demand.occurrences.count == 0 ||
           demand.occurrences.count > demand.occurrences.ids.size())) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Read WKB fulfillment occurrence");
      }
      demands[mapping] = demand;
      auto const source = input_field_offsets[read.input_index] + offset;
      raw_use[source] |= demand.use == WkbFieldUse::raw;
      decoded_use[source] |= demand.use == WkbFieldUse::decoded;
      emptiness_use[source] |= demand.use == WkbFieldUse::prefer_wkb;
    }
  }
  std::pmr::vector<SourceForms> source_fields(resource);
  source_fields.reserve(source_field_count);
  for (std::size_t input_index = 0; input_index < schema.inputs().size();
       ++input_index) {
    auto const& expected_input = schema.inputs()[input_index];
    auto const* supplied =
        find_caller_input(descriptor, caller_order, expected_input.read_id);
    if (supplied == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "execution input inventory");
    }
    if (!bytes_equal(bytes(supplied->input_id), schema.text(expected_input.input_id))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "execution input source");
    }
    auto* table = supplied->table;
    if (table->creator_pid() != process) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "table process mismatch");
    }
    rollback.retain(table);
    auto const& metadata = table->metadata();
    if (table->context() != context) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "table context mismatch");
    }
    if (!identity_equal(supplied->table_owner, metadata.table_owner) ||
        !identity_equal(supplied->table_version, metadata.table_version)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_STALE_DATA, "table identity echo");
    }
    if (!bytes_equal(bytes(supplied->input_id), table_text(metadata, metadata.input_id))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "table input ID");
    }
    if (!bytes_equal(schema.text(expected_input.row_domain_name),
                     table_text(metadata, metadata.row_domain_name))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "table row domain");
    }
    if (expected_input.shape == CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR && metadata.row_count != 1) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "scalar input row count");
    }
    if (table->native_state() == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "table native state");
    }
    cugeo_geometry_cudf_geometry_occurrences const* selection{};
    if (auto const* supplied_selection = supplied->geometry_occurrences) {
      require_header(*supplied_selection, "geometry occurrences ABI");
      auto const& map = *supplied_selection;
      if (map.reserved0 || !reserved_zero(map.reserved, std::size(map.reserved)))
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "geometry occurrences reserved");
      if (!map.source || map.source->creator_pid() != process ||
          !map.schema || !map.array || !external_owner_usable(map.storage_owner))
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrences ownership");
      if (map.source->context() != context)
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "geometry occurrences context");
      auto const& original = map.source->metadata();
      if (!identity_equal(map.source_owner, original.table_owner) ||
          !identity_equal(map.source_version, original.table_version) ||
          !identity_equal(map.source_row_domain_owner, original.row_domain_owner) ||
          !identity_equal(map.source_row_domain_version, original.row_domain_version) ||
          !identity_equal(map.source_owner, metadata.table_owner) ||
          !identity_equal(map.source_version, metadata.table_version) ||
          !identity_equal(map.source_row_domain_owner, metadata.row_domain_owner) ||
          !identity_equal(map.source_row_domain_version, metadata.row_domain_version) ||
          map.source_row_count != original.row_count || map.source_row_count != metadata.row_count)
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "geometry occurrences source domain");
      if (map.source_ordinal >= original.columns.size())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrence source ordinal");
      auto const& array = geometry_occurrence_array(map.schema, map.array).array;
      if (static_cast<std::uint64_t>(array.length) != map.row_count)
        throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "geometry occurrence record extent");
      if (array.offset > INT64_MAX / 8 - array.length)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrence record offset");
      if (!identity_nonzero(map.row_domain_owner) || !identity_nonzero(map.row_domain_version) ||
          identity_equal(map.row_domain_owner, original.row_domain_owner))
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY, "geometry occurrences selected domain");
      if (map.row_count > context->info().maximum_rows ||
          map.row_count > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "geometry occurrences extent");
      rollback.retain(map.source);
      rollback.owners.push_back(map.storage_owner);
      retain_external_owner(map.storage_owner);
      if (result->occurrences_.empty()) result->occurrences_.reserve(schema.inputs().size());
      result->occurrences_.push_back(map);
      selection = &result->occurrences_.back();
    }
    result->inputs_.push_back({table, selection ? selection->row_count : metadata.row_count,
                               expected_input.read_id, selection});
    auto const expected_fields = schema.fields_for_input(input_index);
    auto const input_id = schema.text(expected_input.input_id);
    for (std::size_t source_field_offset = 0;
         source_field_offset < expected_fields.size(); ++source_field_offset) {
      auto const& expected = expected_fields[source_field_offset];
      if (expected.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY) {
        source_fields.push_back({validate_field(expected, 0, schema.text(expected.name),
                                                metadata, native_ops,
                                                table->native_state()),
                                 std::nullopt});
        continue;
      }
      auto const source = input_field_offsets[input_index] + source_field_offset;
      source_fields.push_back(validate_wkb_field(
          schema, expected, input_id, raw_use[source] != 0, decoded_use[source] != 0,
          emptiness_use[source] != 0, metadata, native_ops, table->native_state()));
    }
  }

  result->reads_.reserve(schema.reads().size());
  result->fields_.reserve(mapping_count);
  for (std::size_t read_index = 0, mapping_offset = 0;
       read_index < schema.reads().size(); ++read_index) {
    auto const& read = schema.reads()[read_index];
    BoundRead bound{read.relation_id, read.input_index, result->fields_.size(),
                    read.field_count};
    auto const mappings = schema.fields_for_read(read_index);
    for (std::size_t mapping_index = 0; mapping_index < mappings.size();
         ++mapping_index, ++mapping_offset) {
      auto const source = input_field_offsets[read.input_index] +
                          mappings[mapping_index].source_field_offset;
      auto const& forms = source_fields[source];
      auto const& demand = demands[mapping_offset];
      // A preferred WKB form is used whenever the input carries it.
      auto const decoded = demand.use == WkbFieldUse::decoded ||
                           !forms.declared.has_value();
      auto const fulfils = demand.use == WkbFieldUse::decoded ||
                           (demand.use == WkbFieldUse::prefer_wkb && decoded);
      auto const& form = decoded ? forms.decoded : forms.declared;
      if (!form.has_value()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Read source field form");
      }
      auto mapping = *form;
      if (demand.point_xy &&
          (mapping.kind != BoundFieldKind::geometry ||
           (mapping.geometry_family_mask & ~CUGEO_GEOMETRY_CUDF_FAMILY_POINT) != 0 ||
           mapping.geometry_axes != CUGEO_GEOMETRY_CUDF_AXES_XY)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "checked XY Point source decode");
      }
      mapping.output_field_id = mappings[mapping_index].output_field_id;
      if (fulfils) {
        if (demand.srid && mapping.geometry_srid != *demand.srid) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "WKB decode requested SRID");
        }
        mapping.fulfillment_occurrence_id = demand.occurrences.ids.front();
        mapping.fulfillment_occurrence_ids = demand.occurrences.ids;
        mapping.fulfillment_occurrence_count = demand.occurrences.count;
      } else if (decoded) {
        mapping.fulfillment = BoundFieldFulfillment::unread;
      }
      result->fields_.push_back(mapping);
    }
    result->reads_.push_back(bound);
  }

  // Both vectors were constructed from the exact caller resource. Swapping is
  // allocation-free, so retained ownership crosses one nonthrowing boundary.
  result->retained_tables_.swap(rollback.tables);
  result->occurrence_owners_.swap(rollback.owners);
  result->program_ = program;
  result->owns_retains_ = true;
  rollback.armed = false;
  return result;
}

std::unique_ptr<ProgramTableBinding> retain_program_binding(
    cugeo_geometry_cudf_program* program, std::pmr::memory_resource* resource) {
  if (program == nullptr || resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null program binding input");
  }
  std::unique_ptr<ProgramTableBinding> result{new ProgramTableBinding(resource)};
  program->retain();
  result->program_ = program;
  result->owns_retains_ = true;
  return result;
}

}
