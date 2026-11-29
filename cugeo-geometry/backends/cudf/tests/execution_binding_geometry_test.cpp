// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "execution_binding_fixtures.hpp"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

namespace cugeo::geometry::cudf::test::execution_binding {
namespace {

// Nullable XY spatial type with possible EMPTY values and a numeric SRID,
// or an unknown CRS.
TypeEntry spatial_type(std::uint32_t family, std::int32_t srid = 0,
                       bool unknown_crs = false,
                       std::uint32_t logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
  auto const digest = *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
      family, 1u, true, true, srid, unknown_crs, logical_type);
  TypeEntry entry{logical_type, 1u, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
                  family, CUGEO_GEOMETRY_CUDF_AXES_XY, srid, {}};
  std::memcpy(entry.type_digest.data(), digest.bytes, 32);
  return entry;
}

// Marks every row of `geometry` as a row its decode admitted as NULL
// (cugeo_geometry_cudf_provider_geometry_sidecar_desc::rejected), or clears the marks.
void set_rejected(cugeo::geometry::cudf::detail::GeometryPreflight& geometry, bool rejected) {
  geometry.rejected_address = rejected ? std::uintptr_t{0x2000} : 0;
  geometry.rejected_bytes = rejected ? geometry.row_count : 0;
  geometry.rejection_status = rejected ? CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH : CUGEO_GEOMETRY_CUDF_SUCCESS;
}

}

void geometry_occurrence_binding() {
  auto const type = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  ProgramFixture fixture;
  fixture.use_authority(type);
  auto native = handles(fixture, false, 7, &type);
  const_cast<cugeo_geometry_cudf_context_info&>(native.context->info()).maximum_rows = 1024;
  auto inputs = execution_inputs(native);
  auto descriptor = execute_desc(*native.program, inputs);
  int releases{};
  auto owner_desc = cugeo_geometry_cudf_external_owner_desc{};
  owner_desc.struct_size = sizeof(owner_desc);
  owner_desc.state = &releases;
  owner_desc.release = [](void* state) { ++*static_cast<int*>(state); };
  auto* owner = cugeo::geometry::cudf::detail::create_external_owner(
      owner_desc, std::pmr::get_default_resource());
  auto* resource = std::pmr::get_default_resource();
  TablePreflight source_metadata{native.tables[0]->metadata(), resource};
  auto const projected = source_metadata.geometries.front();
  source_metadata.geometries.clear();
  source_metadata.field_index.clear();
  ColumnPreflight source_field{};
  source_field.field_id = projected.field_id;
  source_field.field_name = projected.field_name;
  source_field.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  source_field.row_count = source_metadata.row_count;
  source_metadata.columns.push_back(source_field);
  source_metadata.field_index.emplace(
      source_field.field_id, cugeo::geometry::cudf::detail::TableFieldIndexEntry{false, 0});
  std::unique_ptr<cugeo_geometry_cudf_table, decltype(&cugeo::geometry::cudf::detail::release_table)> source{
      cugeo::geometry::cudf::detail::copy_table(native.context, source_metadata, resource,
                                     new FakeNativeState, destroy_dummy),
      cugeo::geometry::cudf::detail::release_table};
  auto const& original = source->metadata();
  cugeo_geometry_cudf_geometry_occurrences map{};
  map.struct_size = sizeof(map);
  map.source = source.get();
  map.source_row_count = original.row_count;
  map.source_version = original.table_version;
  map.source_owner = original.table_owner;
  map.source_row_domain_version = original.row_domain_version;
  map.source_row_domain_owner = original.row_domain_owner;
  map.row_count = 3;
  map.row_domain_version = {91, 1};
  map.row_domain_owner = {91, 2};
  ArrowSchema schema{};
  schema.format = "L";
  schema.release = [](ArrowSchema*) {};
  void const* buffers[]{nullptr, reinterpret_cast<void const*>(std::uintptr_t{0x1000})};
  ArrowDeviceArray array{};
  array.device_type = ARROW_DEVICE_CUDA;
  array.array.length = 3;
  array.array.n_buffers = 2;
  array.array.buffers = buffers;
  array.array.release = [](ArrowArray*) {};
  map.schema = &schema;
  map.array = &array;
  map.storage_owner = owner;
  inputs[0].geometry_occurrences = &map;
  auto bind = [&] {
    return cugeo::geometry::cudf::test::bind_test_tables(native.context, native.program,
        descriptor, std::pmr::get_default_resource(), kOps);
  };
  {
    auto binding = bind();
    assert(binding->inputs()[0].rows == map.row_count);
    assert(binding->inputs()[0].table->metadata().row_count == 7);
    assert(binding->inputs()[0].geometry_occurrences->source == map.source);
    cugeo::geometry::cudf::detail::release_external_owner(owner);
    assert(releases == 0);
  }
  assert(releases == 1);
  owner = cugeo::geometry::cudf::detail::create_external_owner(owner_desc, std::pmr::get_default_resource());
  map.storage_owner = owner;
  auto const good = map;
  map.struct_size = 0;
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  map = good; map.reserved[0] = 1;
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  for (auto field : {&map.source_version, &map.source_owner,
                     &map.source_row_domain_version, &map.source_row_domain_owner}) {
    map = good; ++field->lo;
    assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  for (auto const ordinal : {UINT64_MAX, static_cast<std::uint64_t>(original.columns.size())}) {
    map = good;
    map.source_ordinal = ordinal;
    assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  map = good; ++map.source_row_count;
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  auto const& other = native.tables[1]->metadata();
  map = good;
  map.source = native.tables[1];
  map.source_row_count = other.row_count;
  map.source_owner = other.table_owner;
  map.source_version = other.table_version;
  map.source_row_domain_owner = other.row_domain_owner;
  map.source_row_domain_version = other.row_domain_version;
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  map = good; map.row_domain_owner = {};
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
  map = good; map.row_domain_owner = original.row_domain_owner;
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
  map = good; map.row_domain_version = {};
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
  auto foreign = handles(fixture, false, 7, &type);
  map = good; map.source = foreign.tables[0];
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  map = good; map.row_count = std::uint64_t{1} << 32;
  array.array.length = static_cast<std::int64_t>(map.row_count);
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  array.array.length = 3;
  map = good; map.storage_owner = nullptr;
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  map = good;
  array.array.offset = INT64_MAX;
  assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  array.array.offset = 0;
  auto const references = native.tables[0]->reference_count_for_test();
  auto const source_references = source->reference_count_for_test();
  bool succeeded{};
  for (std::size_t fail_at = 0; fail_at < 128 && !succeeded; ++fail_at) {
    FailingResource resource(fail_at);
    auto const outcome = status([&] {
      auto binding = cugeo::geometry::cudf::test::bind_test_tables(native.context, native.program,
          descriptor, &resource, kOps);
    });
    assert(outcome == CUGEO_GEOMETRY_CUDF_SUCCESS || outcome == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
    assert(resource.outstanding() == 0);
    assert(native.tables[0]->reference_count_for_test() == references);
    assert(source->reference_count_for_test() == source_references);
    assert(releases == 1);
    succeeded = outcome == CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  assert(succeeded);
  inputs[0].geometry_occurrences = nullptr;
  assert(bind()->inputs()[0].rows == 7);
  cugeo::geometry::cudf::detail::release_external_owner(owner);
  assert(releases == 2);
}

void geometry_binding() {
  geometry_occurrence_binding();
  for (std::int32_t const srid : {0, 1, 3857, 4326, 999999}) {
    auto const type = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, srid);
    ProgramFixture labeled;
    labeled.use_authority(type);
    auto native = handles(labeled, false, 7, &type);
    auto inputs = execution_inputs(native);
    auto descriptor = execute_desc(*native.program, inputs);
    auto bind = [&] {
      return cugeo::geometry::cudf::test::bind_test_tables(native.context, native.program,
          descriptor, std::pmr::get_default_resource(), kOps);
    };
    auto binding = bind();
    assert(binding->fields_for_read(0)[0].geometry_srid == srid);
    binding.reset();
    auto& geometry = const_cast<TablePreflight&>(native.tables[0]->metadata()).geometries[0];
    geometry.srid = srid == 4326 ? 3857 : 4326;
    assert(status([&] { (void)bind(); }) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
    geometry.srid = srid;
    for (std::size_t i = 0; i < labeled.descriptor.field_count; ++i) {
      auto& value = labeled.semantics[i * 4 + 1];
      value.geometry_family_mask = 0;
      value.geometry_srid = 0;
      value.geometry_flags = 0;
    }
    auto no_facts = handles(labeled, false, 7, &type);
    auto missing_inputs = execution_inputs(no_facts);
    auto missing = execute_desc(*no_facts.program, missing_inputs);
    assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
        no_facts.context, no_facts.program, missing,
        std::pmr::get_default_resource(), kOps); }) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  }
  auto const& point = spatial_type(1);
  auto const& polygon = spatial_type(4);
  ProgramFixture fixture;
  fixture.use_authority(point);
  auto owned = handles(fixture, false, 7, &point);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  auto binding = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(),
      kOps);
  assert(binding->fields_for_read(0)[0].kind == BoundFieldKind::geometry);
  assert(binding->fields_for_read(0)[0].fulfillment ==
         cugeo::geometry::cudf::detail::BoundFieldFulfillment::direct);
  binding.reset();

  auto& metadata = const_cast<TablePreflight&>(owned.tables[0]->metadata());
  auto& geometry = metadata.geometries[0];
  set_rejected(geometry, true);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const geography_entry =
      spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 4326, false, CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY);
  ProgramFixture geography_fixture;
  geography_fixture.use_authority(geography_entry);
  auto geography_owned = handles(geography_fixture, false, 7, &geography_entry);
  auto geography_inputs = execution_inputs(geography_owned);
  auto geography_descriptor = execute_desc(*geography_owned.program, geography_inputs);
  auto& geography = const_cast<TablePreflight&>(geography_owned.tables[0]->metadata()).geometries[0];
  auto bind_geography = [&] {
    return cugeo::geometry::cudf::test::bind_test_tables(
        geography_owned.context, geography_owned.program, geography_descriptor,
        std::pmr::get_default_resource(), kOps);
  };
  auto geography_binding = bind_geography();
  auto const& geography_field = geography_binding->fields_for_read(0)[0];
  assert(geography_field.kind == BoundFieldKind::geometry &&
         geography_field.fulfillment ==
             cugeo::geometry::cudf::detail::BoundFieldFulfillment::direct &&
         geography_field.geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT &&
         geography_field.geometry_srid == 4326);
  geography_binding.reset();
  // A typed Geography field binds its decode's rejected rows like Geometry.
  set_rejected(geography, true);
  assert(status([&] { (void)bind_geography(); }) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  set_rejected(geography, false);
  // A planar Geometry sidecar does not carry Geography meaning.
  auto const geography_digest = geography.type_digest;
  std::memcpy(geography.type_digest.bytes,
              spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 4326).type_digest.data(), 32);
  assert(status([&] { (void)bind_geography(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  geography.type_digest = geography_digest;
  geography.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  assert(status([&] { (void)bind_geography(); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  geography.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;
  geography.srid = 3857;
  assert(status([&] { (void)bind_geography(); }) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  geography.srid = 4326;
  assert(status([&] { (void)bind_geography(); }) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  set_rejected(geometry, false);
  geometry.family_mask = polygon.family_mask;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  geometry.family_mask = point.family_mask;
  geometry.axes += 1;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  geometry.axes = point.axes;
  geometry.srid += 1;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  geometry.srid = point.srid;
  // The fixture's planar XY/absent-CRS digest makes the axes and SRID
  // mutations qualification mismatches.
  for (auto const axes : {CUGEO_GEOMETRY_CUDF_AXES_XYZ, CUGEO_GEOMETRY_CUDF_AXES_XYM, CUGEO_GEOMETRY_CUDF_AXES_XYZM}) {
    geometry.axes = static_cast<std::uint32_t>(axes);
    assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                      owned.context, owned.program, descriptor,
                      std::pmr::get_default_resource(), kOps); }) ==
           CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  }
  geometry.axes = point.axes;
  geometry.srid = 4326;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  geometry.srid = point.srid;

  auto saved_digest = geometry.type_digest;
  geometry.type_digest.bytes[0] ^= 1;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  geometry.type_digest = saved_digest;
  geometry.nullable = false;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  geometry.nullable = true;

  auto* native = static_cast<FakeNativeState*>(owned.tables[0]->native_state());
  native->geometries[0].observed_family_mask = polygon.family_mask;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  native->geometries[0].observed_family_mask = point.family_mask;
  native->geometries[0].geometry_owner.lo += 1;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
}

void wkb_sidecar_binding() {
  auto const& point = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  WkbBindingFixture fixture;
  auto owned = handles(fixture, false, 7, &point);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  auto binding = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor,
      std::pmr::get_default_resource(), kOps, cugeo::geometry::cudf::test::decode_claim({42}));
  auto const& mapping = binding->fields_for_read(0)[0];
  assert(mapping.kind == BoundFieldKind::geometry);
  assert(mapping.fulfillment == cugeo::geometry::cudf::detail::BoundFieldFulfillment::
                                    source_adapter_wkb_decode);
  assert(mapping.fulfillment_occurrence_id == 42);
  assert(mapping.fulfillment_occurrence_count == 1);
  assert(mapping.fulfills_occurrence(42));
  assert(!mapping.fulfills_occurrence(41));
  assert(mapping.geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(mapping.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY);
  assert(mapping.geometry_srid == 0);
  binding.reset();

  auto equivalent_binding = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(), kOps,
      cugeo::geometry::cudf::test::decode_claim({42, 84}));
  auto const& equivalent_mapping = equivalent_binding->fields_for_read(0)[0];
  assert(equivalent_mapping.fulfillment_occurrence_id == 42);
  assert(equivalent_mapping.fulfillment_occurrence_count == 2);
  assert(equivalent_mapping.fulfills_occurrence(42));
  assert(equivalent_mapping.fulfills_occurrence(84));
  assert(!equivalent_mapping.fulfills_occurrence(43));
  equivalent_binding.reset();

  auto& metadata = const_cast<TablePreflight&>(owned.tables[0]->metadata());
  auto& geometry = metadata.geometries[0];
  auto const saved_name = geometry.field_name;
  geometry.field_name = metadata.input_id;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps, cugeo::geometry::cudf::test::decode_claim({42})); }) ==
         CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  geometry.field_name = saved_name;
  auto reject_type = [&] {
    assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                      owned.context, owned.program, descriptor,
                      std::pmr::get_default_resource(), kOps,
                      cugeo::geometry::cudf::test::decode_claim({42})); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  };
  auto const saved_digest = geometry.type_digest;
  geometry.type_digest = *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 1u, true, false, 0, false);
  reject_type();
  geometry.type_digest = saved_digest;
  geometry.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  reject_type();
  geometry.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
  auto restored = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(), kOps,
      cugeo::geometry::cudf::test::decode_claim({42}));
  restored.reset();
  // The decoded form of a Binary field binds a decode's rejected rows: the
  // geom_from_wkb it fulfils raises them.
  set_rejected(geometry, true);
  auto rejected = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(), kOps,
      cugeo::geometry::cudf::test::decode_claim({42}));
  assert(rejected->fields_for_read(0)[0].fulfills_occurrence(42));
  rejected.reset();
  set_rejected(geometry, false);
  geometry.nullable = false;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps, cugeo::geometry::cudf::test::decode_claim({42})); }) ==
         CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH);
  geometry.nullable = true;
  geometry.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps, cugeo::geometry::cudf::test::decode_claim({42})); }) ==
         CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  geometry.family_mask = point.family_mask;
  ++geometry.axes;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps, cugeo::geometry::cudf::test::decode_claim({42})); }) ==
         CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  geometry.axes = point.axes;
  ++geometry.srid;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps, cugeo::geometry::cudf::test::decode_claim({42})); }) ==
         CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);

  // Without a decode claim the Binary field cannot bind geometry storage.
  geometry.srid = point.srid;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
}

// One Binary field bound per Read demand: decoded binds the geometry, raw
// the WKB column, unread whichever the table carries (geometry only: unread).
void wkb_forms_binding() {
  using cugeo::geometry::cudf::detail::BoundFieldFulfillment;
  using cugeo::geometry::cudf::detail::WkbFieldDemand;
  using cugeo::geometry::cudf::detail::WkbFieldUse;
  auto const& point = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  WkbBindingFixture fixture;
  fixture.fields[0].type_digest = *cugeo::geometry::cudf::detail::canonical_value_type_digest(
      CUGEO_GEOMETRY_CUDF_TYPE_BINARY, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
      CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE, 1);
  std::fill_n(fixture.semantics[3].arguments + 3, 4, 0);
  store_digest(fixture.semantics[3].arguments + 3, fixture.fields[0].type_digest);
  auto owned = handles(fixture, false, 7, &point);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  cugeo::geometry::cudf::detail::ProgramBindingSchema const schema(
      std::pmr::get_default_resource(), owned.program->descriptor());
  auto bind = [&](WkbFieldUse use, bool point_xy = false) {
    WkbFieldDemand demand{use, {}};
    demand.point_xy = point_xy;
    if (use == WkbFieldUse::decoded || use == WkbFieldUse::prefer_wkb) {
      demand.occurrences = cugeo::geometry::cudf::test::decode_claim({42});
    }
    auto binding = cugeo::geometry::cudf::detail::bind_program_tables(
        owned.context, owned.program, descriptor, std::pmr::get_default_resource(), kOps,
        schema,
        {&demand, [](void const* state, std::size_t, std::size_t) {
           return *static_cast<WkbFieldDemand const*>(state);
         }});
    return binding->fields_for_read(0)[0];
  };
  auto const unread = bind(WkbFieldUse::unread);
  assert(unread.kind == BoundFieldKind::geometry &&
         unread.fulfillment == BoundFieldFulfillment::unread &&
         unread.fulfillment_occurrence_count == 0);
  assert(status([&] { (void)bind(WkbFieldUse::raw); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  // Emptiness only, with no WKB: the decoded geometry, fulfilling the decode.
  auto const decoded_emptiness = bind(WkbFieldUse::prefer_wkb);
  assert(decoded_emptiness.kind == BoundFieldKind::geometry &&
         decoded_emptiness.fulfills_occurrence(42));
  assert(bind(WkbFieldUse::decoded, true).fulfills_occurrence(42));

  // The table also carries the WKB the geometry was decoded from.
  auto& metadata = const_cast<TablePreflight&>(owned.tables[0]->metadata());
  ColumnPreflight wkb{};
  wkb.field_id = schema.fields_for_input(0)[0].field_id;
  wkb.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  wkb.nullable = true;
  wkb.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
  wkb.type_digest = schema.fields_for_input(0)[0].type_digest;
  wkb.field_name = metadata.geometries[0].field_name;
  wkb.row_count = metadata.row_count;
  metadata.columns.assign(1, wkb);
  metadata.field_index.at(wkb.field_id).wkb_source = 0;
  auto const raw = bind(WkbFieldUse::raw);
  assert(raw.kind == BoundFieldKind::ordinary && raw.table_field_ordinal == 0 &&
         raw.fulfillment == BoundFieldFulfillment::direct);
  auto const decoded = bind(WkbFieldUse::decoded);
  assert(decoded.kind == BoundFieldKind::geometry && decoded.fulfills_occurrence(42));
  // Emptiness only, with the WKB: the WKB, read from its record headers.
  auto const raw_emptiness = bind(WkbFieldUse::prefer_wkb);
  assert(raw_emptiness.kind == BoundFieldKind::ordinary &&
         raw_emptiness.table_field_ordinal == 0 &&
         raw_emptiness.fulfillment == BoundFieldFulfillment::direct &&
         !raw_emptiness.fulfills_occurrence(42));
  auto const unread_wkb = bind(WkbFieldUse::unread);
  assert(unread_wkb.kind == BoundFieldKind::ordinary &&
         unread_wkb.fulfillment == BoundFieldFulfillment::direct);
}

void narrowed_geometry_binding() {
  auto const declared = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 4326);
  auto bind_decoded = [&](TypeEntry const& decoded) {
    ProgramFixture fixture;
    fixture.use_authority(declared);
    auto owned = handles(fixture, false, 7, &decoded);
    auto inputs = execution_inputs(owned);
    auto descriptor = execute_desc(*owned.program, inputs);
    return status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
        owned.context, owned.program, descriptor, std::pmr::get_default_resource(),
        kOps); });
  };
  assert(bind_decoded(declared) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(bind_decoded(spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 4326)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(bind_decoded(spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 4326)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(bind_decoded(spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, 4326)) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  assert(bind_decoded(spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
                                   4326)) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);

  auto const absent = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
  ProgramFixture fixture;
  fixture.use_authority(absent);
  auto const unknown = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 0, true);
  auto owned = handles(fixture, false, 7, &unknown);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  for (std::uint32_t const families : std::array<std::uint32_t, 2>{
           CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON}) {
    for (std::uint32_t axes_mask = 1; axes_mask <= CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_MASK; ++axes_mask) {
      auto declared_axes = spatial_type(families, 4326);
      auto const digest = *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
          families, axes_mask, true, true, 4326, false);
      std::memcpy(declared_axes.type_digest.data(), digest.bytes, 32);
      ProgramFixture axes_fixture;
      axes_fixture.use_authority(declared_axes);
      for (auto& value : axes_fixture.semantics) {
        if (value.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT)
          value.geometry_flags = 1u | (std::uint64_t{axes_mask} << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT);
      }
      auto const point_xy = spatial_type(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 4326);
      auto decoded = handles(axes_fixture, false, 7, &point_xy);
      auto decoded_inputs = execution_inputs(decoded);
      auto decoded_descriptor = execute_desc(*decoded.program, decoded_inputs);
      assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
          decoded.context, decoded.program, decoded_descriptor,
          std::pmr::get_default_resource(), kOps); }) ==
          ((axes_mask & 1u) != 0 ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH));
    }
  }
}

void zero_row_geometry_evidence() {
  auto const& point = spatial_type(1);
  ProgramFixture fixture;
  fixture.use_authority(point);
  auto owned = handles(fixture, false, 0, &point);
  auto inputs = execution_inputs(owned);
  auto descriptor = execute_desc(*owned.program, inputs);
  for (auto* table : owned.tables) {
    auto* state = static_cast<FakeNativeState*>(table->native_state());
    for (auto& facts : state->geometries) {
      facts.observed_family_mask = 0;
      facts.observed_axes = 0;
    }
  }
  auto binding = cugeo::geometry::cudf::test::bind_test_tables(
      owned.context, owned.program, descriptor, std::pmr::get_default_resource(),
      kOps);
  binding.reset();
  auto* state = static_cast<FakeNativeState*>(owned.tables[0]->native_state());
  state->geometries[0].observed_family_mask = 4;
  assert(status([&] { (void)cugeo::geometry::cudf::test::bind_test_tables(
                    owned.context, owned.program, descriptor,
                    std::pmr::get_default_resource(), kOps); }) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
}

}
