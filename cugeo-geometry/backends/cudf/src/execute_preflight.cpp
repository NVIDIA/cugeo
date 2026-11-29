// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "execute_preflight.hpp"

#include "api_boundary.hpp"
#include "logical_type_contract.hpp"
#include "process_identity.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

bool identity_equal(cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) noexcept {
  return left.hi == right.hi && left.lo == right.lo;
}

bool digest_equal_local(cugeo_geometry_cudf_digest256 const& left,
                        cugeo_geometry_cudf_digest256 const& right) noexcept {
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

bool bytes_equal(cugeo_geometry_cudf_bytes left, cugeo_geometry_cudf_bytes right) noexcept {
  return left.size == right.size &&
         (left.size == 0 ||
          std::memcmp(left.data, right.data, static_cast<std::size_t>(left.size)) == 0);
}

int compare_bytes(cugeo_geometry_cudf_bytes left, cugeo_geometry_cudf_bytes right) noexcept {
  auto const common = static_cast<std::size_t>(std::min(left.size, right.size));
  auto const comparison = common == 0 ? 0 : std::memcmp(left.data, right.data, common);
  if (comparison != 0) return comparison < 0 ? -1 : 1;
  if (left.size == right.size) return 0;
  return left.size < right.size ? -1 : 1;
}

void require_identity(cugeo_geometry_cudf_identity value, char const* subject) {
  if (!identity_nonzero(value)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY, subject);
  }
}

void require_array(std::uint64_t count, void const* pointer,
                   std::size_t element_size, char const* subject) {
  if (count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS ||
      (element_size != 0 &&
       count > std::numeric_limits<std::size_t>::max() / element_size)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  }
  if ((count == 0) != (pointer == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, subject);
  }
}

void validate_execute_header(cugeo_geometry_cudf_execute_desc const& descriptor) {
  require_header(descriptor, "execute descriptor ABI");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "execute descriptor reserved");
  }
  require_array(descriptor.input_count, descriptor.inputs,
                sizeof(cugeo_geometry_cudf_execution_input), "execution input array");
  require_array(descriptor.envelope_count, descriptor.envelopes,
                sizeof(cugeo_geometry_cudf_memory_envelope), "execution envelope array");
  require_array(descriptor.parameter_count, descriptor.parameters,
                sizeof(cugeo_geometry_cudf_parameter_value), "execution parameter array");
}

void validate_contract_shape(cugeo_geometry_cudf_result_contract_identity const& contract) {
  if (      contract.algorithm != CUGEO_GEOMETRY_CUDF_DIGEST_SHA256 ||
      !digest_nonzero(contract.result_contract) ||
      !digest_nonzero(contract.physical_program_seal)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "result contract identity");
  }
}

void validate_input_elements(cugeo_geometry_cudf_execute_desc const& descriptor) {
  for (std::size_t index = 0;
       index < static_cast<std::size_t>(descriptor.input_count); ++index) {
    auto const& input = descriptor.inputs[index];
    require_header(input, "execution input ABI");
    if (!reserved_zero(input.reserved, std::size(input.reserved))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "execution input reserved");
    }
    require_bytes(input.input_id, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, true,
                  "execution input ID");
    if (input.table == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "execution input table");
    }
    require_identity(input.table_version, "execution table version");
    require_identity(input.table_owner, "execution table owner");
  }
}

void validate_envelopes(cugeo_geometry_cudf_context_info const& context,
                        cugeo_geometry_cudf_execute_desc const& descriptor,
                        std::array<std::uint64_t, 4>& output) {
  if (descriptor.envelope_count != output.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "execute envelope count");
  }
  std::array<std::uint64_t, 4> const ceilings{
      context.input_device_bytes, context.spatial_device_bytes,
      context.relational_device_bytes, context.export_device_bytes};
  for (std::size_t index = 0; index < output.size(); ++index) {
    auto const& envelope = descriptor.envelopes[index];
    require_header(envelope, "memory envelope ABI");
    if (envelope.reserved0 != 0 ||
        !reserved_zero(envelope.reserved, std::size(envelope.reserved))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "memory envelope reserved");
    }
    if (envelope.domain != CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "memory envelope order");
    }
    if (envelope.bytes > ceilings[index]) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "memory envelope ceiling");
    }
    output[index] = envelope.bytes;
  }
}

void validate_parameter_payload(cugeo_geometry_cudf_parameter_value const& value,
                                cugeo_geometry_cudf_bytes text) {
  if (value.logical_type < CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
      value.logical_type > CUGEO_GEOMETRY_CUDF_TYPE_TEXT) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "parameter logical type");
  }
  if (value.valid > 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "parameter validity encoding");
  }
  if (value.valid == 0) {
    if (value.value_bits != 0 || text.size != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null parameter payload");
    }
    return;
  }
  bool valid = true;
  if (value.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT) {
    valid = value.value_bits == 0;
  } else {
    valid = text.size == 0;
    if (value.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
      valid = valid && value.value_bits <= 1;
    } else if (value.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32) {
      valid = valid &&
              (value.value_bits <= 0x7fffffffull ||
               value.value_bits >= 0xffffffff80000000ull);
    }
  }
  if (!valid) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "parameter payload encoding");
  }
}

struct ParameterInventory final {
  std::pmr::vector<std::size_t> order;
  std::size_t text_bytes{};

  explicit ParameterInventory(std::pmr::memory_resource* resource) : order(resource) {}
};

ParameterInventory validate_parameters(cugeo_geometry_cudf_execute_desc const& descriptor,
                                       std::pmr::memory_resource* resource) {
  ParameterInventory inventory(resource);
  inventory.order.resize(static_cast<std::size_t>(descriptor.parameter_count));
  std::iota(inventory.order.begin(), inventory.order.end(), std::size_t{0});
  for (std::size_t index = 0; index < inventory.order.size(); ++index) {
    auto const& value = descriptor.parameters[index];
    require_header(value, "parameter value ABI");
    if (!reserved_zero(value.reserved, std::size(value.reserved))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "parameter value reserved");
    }
    require_bytes(value.name, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, true,
                  "parameter name");
    require_bytes(value.text, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, false,
                  "parameter text");
    if (value.name.size > std::numeric_limits<std::size_t>::max() -
                              inventory.text_bytes) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "parameter text total");
    }
    inventory.text_bytes += static_cast<std::size_t>(value.name.size);
    if (value.text.size > std::numeric_limits<std::size_t>::max() -
                              inventory.text_bytes) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "parameter text total");
    }
    inventory.text_bytes += static_cast<std::size_t>(value.text.size);
    if (inventory.text_bytes > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "parameter text total");
    }
    validate_parameter_payload(value, value.text);
  }
  std::sort(inventory.order.begin(), inventory.order.end(), [&](auto left, auto right) {
    return compare_bytes(descriptor.parameters[left].name,
                         descriptor.parameters[right].name) < 0;
  });
  for (std::size_t index = 1; index < inventory.order.size(); ++index) {
    if (bytes_equal(descriptor.parameters[inventory.order[index - 1]].name,
                    descriptor.parameters[inventory.order[index]].name)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate parameter name");
    }
  }
  return inventory;
}

cugeo_geometry_cudf_parameter_value const* find_parameter(
    cugeo_geometry_cudf_execute_desc const& descriptor,
    std::span<std::size_t const> order,
    std::span<std::uint8_t const> name) noexcept {
  cugeo_geometry_cudf_bytes sought{name.data(), name.size()};
  auto found = std::lower_bound(order.begin(), order.end(), sought,
                                [&](std::size_t index, cugeo_geometry_cudf_bytes value) {
    return compare_bytes(descriptor.parameters[index].name, value) < 0;
  });
  if (found == order.end() ||
      compare_bytes(descriptor.parameters[*found].name, sought) != 0) {
    return nullptr;
  }
  return descriptor.parameters + *found;
}

std::optional<std::pair<std::uint64_t, cugeo_geometry_cudf_table*>> source_rows(
    ProgramExecutionSchema const& schema,
    ProgramTableBinding const& binding) {
  auto const& result = schema.result();
  std::uint64_t relation{};
  if (result.source_kind == CUGEO_GEOMETRY_CUDF_REF_RELATION) {
    relation = result.source_subject_id;
  } else if (result.row_behavior == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN) {
    relation = result.domain0;
  } else {
    return std::nullopt;
  }
  std::optional<std::pair<std::uint64_t, cugeo_geometry_cudf_table*>> found;
  for (auto const& read : binding.reads()) {
    if (read.relation_id != relation) continue;
    if (read.input_index >= binding.inputs().size() || found.has_value()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result source relation");
    }
    auto const& input = binding.inputs()[read.input_index];
    found = std::pair{input.rows, input.table};
  }
  return found;
}

}

ProgramExecutionTextRange ExecutePreflight::append(cugeo_geometry_cudf_bytes value) {
  ProgramExecutionTextRange result{text_.size(),
                                   static_cast<std::size_t>(value.size)};
  if (value.size != 0) {
    text_.insert(text_.end(), value.data,
                 value.data + static_cast<std::size_t>(value.size));
  }
  return result;
}

std::span<std::uint8_t const> ExecutePreflight::text(
    ProgramExecutionTextRange range) const noexcept {
  if (range.offset > text_.size() || range.size > text_.size() - range.offset ||
      range.size == 0) {
    return {};
  }
  return {text_.data() + range.offset, range.size};
}

void validate_execute_request(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                              cugeo_geometry_cudf_execute_desc const* descriptor) {
  if (context == nullptr || program == nullptr || descriptor == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null execute preflight input");
  }
  auto const process = current_process_id();
  if (context->creator_pid() != process || program->creator_pid() != process ||
      program->context() != context) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "execute context or process");
  }
  validate_execute_header(*descriptor);
  require_identity(descriptor->expected_program_identity,
                   "expected program identity");
  require_identity(descriptor->result_version, "result version");
  require_identity(descriptor->result_owner, "result owner");
  require_identity(descriptor->result_row_domain_version,
                   "result row domain version");
  require_identity(descriptor->result_row_domain_owner,
                   "result row domain owner");
  validate_contract_shape(descriptor->result_contract);
  if (!identity_equal(descriptor->expected_program_identity,
                      program->info().program_identity)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_STALE_DATA, "expected program identity");
  }
  validate_input_elements(*descriptor);
}

std::unique_ptr<ExecutePreflight> validate_execute(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor, std::pmr::memory_resource* resource,
    BindingNativeOps const& native_ops, StageProgramBinder const* stage_binder) {
  if (resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null execute preflight input");
  }
  validate_execute_request(context, program, descriptor);
  if (stage_binder == nullptr || stage_binder->bind == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execute preflight without a stage binder");
  }

  auto result = std::unique_ptr<ExecutePreflight>(new ExecutePreflight(resource));
  result->binding_ = stage_binder->bind(stage_binder->state, context, program,
                                        *descriptor, resource, native_ops);
  validate_envelopes(context->info(), *descriptor, result->envelopes_);

  auto const* schema = program->execution_schema();
  if (schema == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing program execution schema");
  }
  auto inventory = validate_parameters(*descriptor, resource);
  if (descriptor->parameter_count != schema->parameters().size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "execution parameter inventory");
  }
  result->parameters_.reserve(schema->parameters().size());
  result->text_.reserve(inventory.text_bytes);
  for (auto const& expected : schema->parameters()) {
    auto const expected_name = schema->text(expected.name);
    auto const* supplied = find_parameter(*descriptor, inventory.order, expected_name);
    if (supplied == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "execution parameter inventory");
    }
    auto const& type = schema->operations()[expected.operation_index];
    if (supplied->logical_type != expected.logical_type ||
        supplied->decimal_precision != type.decimal_precision ||
        supplied->decimal_scale != type.decimal_scale ||
        supplied->time_unit != type.time_unit ||
        supplied->timestamp_adjusted_to_utc != type.timestamp_adjusted_to_utc ||
        !digest_equal_local(supplied->type_digest, type.type_digest)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "execution parameter type");
    }
    if (supplied->nullable != expected.nullable ||
        (supplied->valid == 0 && expected.nullable == 0)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
                        "execution parameter nullability");
    }
    validate_parameter_payload(*supplied, supplied->text);
    result->parameters_.push_back(
        {supplied->logical_type, supplied->valid != 0, supplied->value_bits,
         result->append(supplied->name), result->append(supplied->text)});
  }

  if (!digest_equal_local(descriptor->result_contract.result_contract,
                          schema->result_contract_digest())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "result contract digest");
  }
  if (!digest_equal_local(descriptor->result_contract.physical_program_seal,
                          schema->physical_program_seal())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "physical program seal");
  }

  result->result_version_ = descriptor->result_version;
  result->result_owner_ = descriptor->result_owner;
  result->row_domain_version_ = descriptor->result_row_domain_version;
  result->row_domain_owner_ = descriptor->result_row_domain_owner;
  result->contract_ = descriptor->result_contract;
  auto const& sealed_result = schema->result();
  if (sealed_result.shape != CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR &&
      sealed_result.shape != CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR &&
      sealed_result.shape != CUGEO_GEOMETRY_CUDF_SHAPE_RELATION) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "sealed result shape");
  }
  auto require_supported_field = [](auto const& field, bool relation) {
    if (field.logical_type < CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
        field.logical_type > CUGEO_GEOMETRY_CUDF_TYPE_DATE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "sealed result logical type");
    }
    auto const no_decimal =
        field.decimal_precision == 0 && field.decimal_scale == 0;
    auto const no_time =
        field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE &&
        field.timestamp_adjusted_to_utc ==
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
    bool supported{};
    switch (field.logical_type) {
      case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
      case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
      case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
      case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
      case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
        supported = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH && no_decimal &&
                    no_time;
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
        supported = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT && no_decimal &&
                    no_time;
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
        supported = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH &&
                    decimal_value_bytes(field.decimal_precision) != 0 &&
                    field.decimal_scale >= 0 &&
                    field.decimal_scale <= field.decimal_precision && no_time;
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
        supported = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT && no_decimal &&
                    no_time;
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
        supported = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL && no_decimal &&
                    no_time;
        break;
      // A relation's geometry in a result field's layout
      // (result_field_layout_admitted); the geometry type's identity is in
      // its digest alone, checked with the program's fields.
      case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY:
      case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY:
        supported = relation &&
                    result_field_layout_admitted(field.logical_type, field.layout) &&
                    no_decimal && no_time;
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
        supported = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH && no_decimal &&
                    (field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
                     field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
                    field.timestamp_adjusted_to_utc ==
                        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
        supported = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH && no_decimal &&
                    (field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
                     field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
                    field.timestamp_adjusted_to_utc ==
                        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
        break;
      default: break;
    }
    if (supported && !spatial_logical_type(field.logical_type)) {
      supported = canonical_value_type_digest_equal(
          field.logical_type, field.decimal_precision, field.decimal_scale,
          field.time_unit, field.timestamp_adjusted_to_utc, field.nullable,
          field.type_digest);
    }
    if (!supported) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                        "unsupported terminal result field");
    }
  };
  if (sealed_result.shape == CUGEO_GEOMETRY_CUDF_SHAPE_RELATION) {
    for (auto const& field : schema->result_fields()) {
      require_supported_field(field, true);
    }
  } else {
    require_supported_field(sealed_result.scalar_value, false);
  }
  if (sealed_result.shape == CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR) {
    result->rows_known_ = true;
    result->result_rows_ = 1;
  } else if (auto source = source_rows(*schema, result->binding())) {
    result->rows_known_ = true;
    result->result_rows_ = source->first;
    auto const& metadata = source->second->metadata();
    if (!identity_equal(result->row_domain_version_,
                        metadata.row_domain_version) ||
        !identity_equal(result->row_domain_owner_, metadata.row_domain_owner)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "result row domain identity");
    }
  }
  if (result->rows_known_ &&
      (result->result_rows_ > context->info().maximum_rows ||
       result->result_rows_ >
           static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "result row count");
  }
  return result;
}

}
