// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_records.hpp"

#include "logical_type_contract.hpp"
#include "sha256.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace cugeo::geometry::cudf::detail {
namespace {

void put_u32(Sha256& hash, std::uint32_t value) noexcept {
  std::array<std::uint8_t, 4> bytes{};
  for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>(value >> (8u * i));
  hash.update(bytes.data(), bytes.size());
}

void put_u64(Sha256& hash, std::uint64_t value) noexcept {
  std::array<std::uint8_t, 8> bytes{};
  for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>(value >> (8u * i));
  hash.update(bytes.data(), bytes.size());
}

void put_bytes(Sha256& hash, cugeo_geometry_cudf_bytes bytes) noexcept {
  put_u64(hash, bytes.size);
  if (bytes.size != 0) hash.update(bytes.data, static_cast<std::size_t>(bytes.size));
}

void put_digest(Sha256& hash, cugeo_geometry_cudf_digest256 const& digest) noexcept {
  hash.update(digest.bytes, sizeof(digest.bytes));
}

}

cugeo_geometry_cudf_digest256 normalized_program_digest(cugeo_geometry_cudf_program_desc const& descriptor) noexcept {
  Sha256 hash;
  constexpr char domain[] = "spatial-cudf/normalized-program-records";
  hash.update(domain, sizeof(domain));
  hash.update(descriptor.contract_digest, sizeof(descriptor.contract_digest));
  for (auto value : std::array<std::uint64_t, 8>{
           descriptor.stage_count,
           descriptor.stage_input_count,
           descriptor.boundary_count,
           descriptor.field_count,
           descriptor.operation_count,
           descriptor.reference_count,
           descriptor.semantic_count,
           descriptor.demand_count}) {
    put_u64(hash, value);
  }
  for (std::uint64_t i = 0; i < descriptor.stage_count; ++i) {
    auto const& stage = descriptor.stages[i];
    put_u64(hash, stage.stage_id);
    put_u64(hash, stage.output_boundary_id);
    put_u64(hash, stage.input_count);
    put_u64(hash, stage.operation_count);
    put_u64(hash, stage.demand_count);
    put_u64(hash, stage.implementation);
    put_u64(hash, stage.output_kind);
    put_u64(hash, stage.flags);
  }
  for (std::uint64_t i = 0; i < descriptor.stage_input_count; ++i) {
    put_u32(hash, descriptor.stage_inputs[i]);
  }
  std::uint64_t field_cursor = 0;
  for (std::uint64_t i = 0; i < descriptor.boundary_count; ++i) {
    auto const& boundary = descriptor.boundaries[i];
    for (auto value : std::array<std::uint64_t, 9>{
             boundary.boundary_id, boundary.domain_kind, boundary.residency,
             boundary.ordering, boundary.domain0, boundary.domain1, boundary.domain2,
             boundary.field_count, boundary.semantic_count}) {
      put_u64(hash, value);
    }
    for (std::uint64_t j = 0; j < boundary.field_count; ++j) {
      // Transport offsets are validated separately and deliberately excluded
      // from the normalized digest.  Traverse the canonical logical field
      // stream locally so an untrusted offset can neither change identity nor
      // select memory outside the declared field span.
      if (field_cursor >= descriptor.field_count) break;
      auto const& field = descriptor.fields[field_cursor++];
      put_u64(hash, field.field_id);
      put_u64(hash, field.logical_type);
      put_u64(hash, static_cast<std::uint64_t>(static_cast<std::int64_t>(field.decimal_precision)));
      put_u64(hash, static_cast<std::uint64_t>(static_cast<std::int64_t>(field.decimal_scale)));
      put_u64(hash, field.time_unit);
      put_u64(hash, field.timestamp_adjusted_to_utc);
      put_u64(hash, field.nullable);
      put_u64(hash, field.layout);
      // geometry_type is 0 on every other layout, so only GeoArrow fields
      // carry it.
      if (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW ||
          field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB) {
        put_u64(hash, field.geometry_type);
      }
      if (srid_free_layout(field.layout) ||
          (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR && field.srid != 0)) {
        put_u64(hash, static_cast<std::uint64_t>(static_cast<std::int64_t>(field.srid)));
        put_u64(hash, field.srid_source);
      }
      put_digest(hash, field.type_digest);
      put_bytes(hash, field.name);
    }
  }
  for (std::uint64_t i = 0; i < descriptor.operation_count; ++i) {
    auto const& operation = descriptor.operations[i];
    for (auto value : std::array<std::uint64_t, 18>{
             operation.stage_id, operation.operation_index, operation.operation_kind,
             operation.semantic_kind, operation.logical_type,
             static_cast<std::uint64_t>(static_cast<std::int64_t>(operation.decimal_precision)),
             static_cast<std::uint64_t>(static_cast<std::int64_t>(operation.decimal_scale)),
             operation.time_unit, operation.timestamp_adjusted_to_utc, operation.nullable,
             operation.value_valid, operation.value_bits, operation.subject_id,
             operation.input0, operation.input1, operation.input2,
             operation.reference_count, operation.semantic_count}) {
      put_u64(hash, value);
    }
    put_digest(hash, operation.type_digest);
    put_bytes(hash, operation.semantic_name);
    put_bytes(hash, operation.semantic_detail);
  }
  for (std::uint64_t i = 0; i < descriptor.reference_count; ++i) {
    auto const& reference = descriptor.references[i];
    put_u64(hash, reference.kind);
    put_u64(hash, reference.id);
    put_u64(hash, reference.auxiliary);
  }
  for (std::uint64_t i = 0; i < descriptor.semantic_count; ++i) {
    auto const& semantic = descriptor.semantics[i];
    put_u32(hash, semantic.kind);
    put_u32(hash, semantic.tag);
    for (auto argument : semantic.arguments) put_u64(hash, argument);
    put_u32(hash, semantic.geometry_family_mask);
    put_u32(hash, static_cast<std::uint32_t>(semantic.geometry_srid));
    put_u64(hash, semantic.geometry_flags);
    put_bytes(hash, semantic.text0);
    put_bytes(hash, semantic.text1);
  }
  for (std::uint64_t i = 0; i < descriptor.demand_count; ++i) {
    auto const& term = descriptor.demands[i];
    put_u64(hash, term.kind);
    put_u64(hash, term.producer);
    put_u64(hash, term.consumer);
  }
  put_digest(hash, descriptor.required_backend_digest);
  return hash.finish();
}

}
