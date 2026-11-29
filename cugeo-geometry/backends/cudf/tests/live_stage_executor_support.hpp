// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


namespace {

[[maybe_unused]]
std::uint64_t f64(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}

// READ zone -> FILTER name = `name` -> PROJECT [decode(boundary)] -> SCALARIZE.
[[maybe_unused]]
std::uint64_t zone_scalar(StageProgramBuilder& b, std::string const& name,
                          std::uint32_t scalar_id) {
  auto const read = b.read(sb::kZone, sb::kZoneRows,
                           sb::zone_fields({zone::kZoneId, zone::kName, zone::kBoundaryWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(
      read, sb::compare(b, "core:equal", "text_binary",
                        {b.field_in(read, zone::kName), b.literal_text(name)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const region =
      sb::geom_from_wkb(b, b.field_in(filter, zone::kBoundaryWkb), sb::kRegionFamilies);
  auto const project =
      b.project(filter, {region}, {{scalar_id - 1, "zone_geometry", b.occurrence_type(region)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  return b.scalarize(project,
                     {scalar_id, "zone_geometry_scalar", sb::geometry(sb::kRegionFamilies, true)});
}

// READ zone -> FILTER name = `name` -> PROJECT [decode(boundary)] -> LIMIT 1
// (ZERO_OR_ONE): a zero-or-one relation that carries a region geometry.
[[maybe_unused]]
std::uint64_t zone_row(StageProgramBuilder& b, std::string const& name, std::uint32_t id) {
  auto const read = b.read(sb::kZone, sb::kZoneRows,
                           sb::zone_fields({zone::kZoneId, zone::kName, zone::kBoundaryWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(
      read, sb::compare(b, "core:equal", "text_binary",
                        {b.field_in(read, zone::kName), b.literal_text(name)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const region =
      sb::geom_from_wkb(b, b.field_in(filter, zone::kBoundaryWkb), sb::kRegionFamilies);
  auto const project = b.project(filter, {region}, {{id, "g", b.occurrence_type(region)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  return b.limit(project, 1);
}

// READ trip -> FILTER id = `id` (or id < 0 when `id` is empty) -> PROJECT
// [decode(pickup)] -> LIMIT 1 (ZERO_OR_ONE): a zero-or-one Point geometry.
[[maybe_unused]]
std::uint64_t trip_point_row(StageProgramBuilder& b, std::optional<std::int64_t> id,
                             std::uint32_t output) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const key = b.field_in(read, trip::kId);
  auto const filter = b.filter(
      read, id.has_value()
                ? sb::compare(b, "core:equal", "int64",
                              {key, b.literal(sb::int64(false), true, sb::signed_bits(*id))})
                : sb::compare(b, "core:less_than", "int64",
                              {key, b.literal(sb::int64(false), true, 0)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const point = sb::geom_from_wkb(b, b.field_in(filter, trip::kPickupWkb), sb::kPointFamily);
  auto const project = b.project(filter, {point}, {{output, "g", b.occurrence_type(point)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  return b.limit(project, 1);
}

struct Tables final {
  cugeo_geometry_cudf_table* trip{};
  cugeo_geometry_cudf_table* zone{};
  Chunks chunks;  // trip in contiguous chunks, one of them empty
};

[[maybe_unused]]
std::vector<Input> both(Tables const& t) { return {{sb::kZone, t.zone}, {sb::kTrip, t.trip}}; }
[[maybe_unused]]
std::vector<Input> trip_only(Tables const& t) { return {{sb::kTrip, t.trip}}; }

using Build = std::function<void(StageProgramBuilder&)>;

[[maybe_unused]]
Run execute(Executor& executor, Build const& build, std::vector<Input> inputs,
            Chunks* chunks = nullptr) {
  StageProgramBuilder b;
  build(b);
  return executor.run(b, std::move(inputs), chunks);
}

// Imports the trip and zone tables and the trip in contiguous chunks
// [0,17) [17,17) [17,30) [30,48): the empty chunk is admitted by the
// chunk-stream contract.
Tables import_tables(Context const& context) {
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  tables.zone = import_zone(context);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  return tables;
}

void release_tables(Tables& tables) {
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
}

}
