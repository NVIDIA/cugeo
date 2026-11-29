// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Timing probe (not a ctest): a hand-built stage program over SpatialBench
// Parquet data, EQUI_JOIN trip x customer ON t_custkey = c_custkey, then
// - ordered|tolerance: the generic AGGREGATE GROUP BY c_custkey of COUNT(*)
//   and AVG(t_fare::float8) under that Float8 contract (ORDERED is refused:
//   EQUI_JOIN pairs have no defined order);
// - q5: AGGREGATE GROUP BY c_custkey, c_name,
//   date_trunc('month', t_pickuptime) of ST_Collect(dropoff Point) and
//   COUNT(*) under its hull-members strategy, FILTER HAVING COUNT(*) > 5,
//   PROJECT ST_Area(ST_ConvexHull(collected)) (SpatialBench Q5 without its
//   ORDER BY/LIMIT);
// - q5-generic: all of SpatialBench Q5 (ORDER BY area DESC, c_custkey, month
//   LIMIT 100) as that composition plus a TOP_K stage.
// For the Q5 modes, CUGEO_GEOMETRY_CUDF_PROBE_HAVING sets the HAVING threshold (5),
// CUGEO_GEOMETRY_CUDF_PROBE_ASC=1 orders by the area ascending and CUGEO_GEOMETRY_CUDF_PROBE_NO_MONTH=1
// drops the month key.
// Prints the warm median and, per run, the relational scratch peak, the
// cugeo-geometry-cuda owned-memory peak growth and the hull member reductions.
// CUGEO_GEOMETRY_CUDF_PROBE_RELATIONAL_MIB sets the relational budget, which sizes the
// EQUI_JOIN pages; CUGEO_GEOMETRY_CUDF_PROBE_MERGE_ROWS overrides the merge threshold.
#include "stage_program_builder.hpp"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "live_stage_support.hpp"
#pragma GCC diagnostic pop

#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;

// A loaded Parquet table. Parquet field ids are projection ordinals (both
// tables start at 1), so the Reads mint program ids `base + ordinal`.
struct Loaded final {
  cugeo_geometry_cudf_table* table{};
  std::vector<std::uint32_t> ids;
  std::vector<sb::Type> types;
  std::uint32_t base{};
  [[nodiscard]] std::uint32_t id(std::size_t ordinal) const {
    return base + static_cast<std::uint32_t>(ordinal);
  }
  [[nodiscard]] sb::FieldSpec field(std::size_t ordinal, std::string name) const {
    return {id(ordinal), std::move(name), types[ordinal], ids[ordinal]};
  }
};

Loaded load(Context const& context, std::string const& path, char const* input,
            char const* domain, std::vector<std::string> const& columns, std::uint32_t base) {
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  desc.path = bytes(path);
  cugeo_geometry_cudf_parquet_source* source{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_parquet_source_open(context.value, &desc, &source, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "open %s: %s", path.c_str(), diag.message);
  std::vector<cugeo_geometry_cudf_bytes> names;
  for (auto const& column : columns) names.push_back(bytes(column));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = names.size();
  projection.columns = names.data();
  projection.input_id = bytes(input);
  projection.row_domain_name = bytes(domain);
  Loaded loaded;
  loaded.base = base;
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_parquet_source_read(source, &projection, &loaded.table, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "read %s: %s", path.c_str(), diag.message);
  cugeo_geometry_cudf_parquet_source_release(source);
  for (std::size_t c = 0; c < columns.size(); ++c) {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_table_get_column_info(loaded.table, c, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "column info");
    loaded.ids.push_back(info.field_id);
    loaded.types.push_back({info.logical_type, info.decimal_precision, info.decimal_scale,
                            info.time_unit, info.timestamp_adjusted_to_utc, info.nullable != 0});
  }
  return loaded;
}

// A borrowed device column of a Parquet-read table.
cugeo_geometry_cudf_table_cuda_column_view borrow(cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "borrow column %llu: %s", static_cast<unsigned long long>(ordinal), diag.message);
  return view;
}

// The values of an 8-byte fixed-width Parquet column, copied to the host.
std::vector<std::optional<std::int64_t>> host_int64(Context const& context, cugeo_geometry_cudf_table* table,
                                                    std::uint64_t ordinal) {
  auto const view = borrow(table, ordinal);
  CHECK(view.values_bytes == view.row_count * sizeof(std::int64_t), "8-byte column");
  std::vector<std::int64_t> values(view.row_count);
  std::vector<std::uint8_t> bits;
  CurrentContext current{context.cuda()};
  cuda_check(cuStreamSynchronize(reinterpret_cast<CUstream>(view.cuda.producer_handle)));
  cuda_check(cuMemcpyDtoH(values.data(), reinterpret_cast<CUdeviceptr>(view.values),
                          view.values_bytes));
  auto const bitmask = view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
  if (bitmask) {
    bits.resize(view.validity.byte_length);
    cuda_check(cuMemcpyDtoH(bits.data(), reinterpret_cast<CUdeviceptr>(view.validity.data),
                            bits.size()));
  } else {
    CHECK(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, "validity encoding");
  }
  std::vector<std::optional<std::int64_t>> out(view.row_count);
  for (std::size_t row = 0; row < values.size(); ++row) {
    auto const bit = view.validity.bit_offset + row;
    if (!bitmask || ((bits[bit / 8] >> (bit % 8)) & 1u) != 0) out[row] = values[row];
  }
  return out;
}

// The Point geometry of a Parquet WKB column, decoded on the device.
Decoded decode_points(Context const& context, cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  auto const view = borrow(table, ordinal);
  Decoded result;
  result.version = next_identity();
  cugeo_geometry_cuda_cuda_wkb_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
  desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  desc.flags = CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY;  // planar stage operand
  desc.rows = view.row_count;
  desc.payload_bytes = view.chars_bytes;
  desc.payload = view.chars;
  desc.offsets = view.offsets;
  desc.offsets_bytes = view.offsets_bytes;
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
    CHECK(view.validity.bit_offset == 0, "WKB validity offset");
    desc.validity = static_cast<std::uint8_t const*>(view.validity.data);
    desc.validity_bytes = view.validity.byte_length;
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
  } else {
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
  }
  desc.identity.hi = result.version.hi;
  desc.identity.lo = result.version.lo;
  desc.identity.assurance_hi = result.version.hi;
  desc.identity.assurance_lo = result.version.lo;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  desc.cuda_context = context.cuda();
  desc.producer_stream = reinterpret_cast<CUstream>(view.cuda.producer_handle);
  desc.device_ordinal = context.info.device_ordinal;
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_geometry_decode_wkb_device(context.spatial, &desc, &result.geometry, &stats,
                                         &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "decode wkb: %s", diag.message);
  result.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_geometry_get_info(context.spatial, result.geometry, &result.info, &diag) ==
            CUGEO_GEOMETRY_CUDA_SUCCESS,
        "geometry info: %s", diag.message);
  return result;
}

// The Q5 trip input: t_custkey, t_pickuptime and the decoded t_dropoffloc
// Points imported as one table (Parquet WKB binds only through a decoded
// geometry sidecar). Program ids base + source ordinal, as in `trip`.
std::uint64_t table_rows(cugeo_geometry_cudf_table* table) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_table_get_info(table, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "table info");
  return info.row_count;
}

Loaded import_q5_trips(Context const& context, Loaded const& trip) {
  auto const rows = borrow(trip.table, 0).row_count;
  TableImport table(context, rows);
  table.fixed<std::int64_t>(trip.id(0), "t_custkey", trip.types[0],
                            host_int64(context, trip.table, 0));
  table.fixed<std::int64_t>(trip.id(2), "t_pickuptime", trip.types[2],
                            host_int64(context, trip.table, 2));
  table.geometry(trip.id(3), "t_dropoffloc", trip.types[3].nullable,
                 decode_points(context, trip.table, 3));
  Loaded imported = trip;
  imported.table = table.import("trip", "trip_rows");
  for (std::size_t ordinal = 0; ordinal < imported.ids.size(); ++ordinal) {
    imported.ids[ordinal] = imported.id(ordinal);
  }
  return imported;
}

// Resources sized like cugeo-geometry-query's local-file development context: every
// domain may use the free device memory less a headroom of max(total / 8,
// 2 GiB), capped at half of what is free; the full row envelope.
ContextResources development_resources() {
  CUdevice device{};
  cuda_check(cuDeviceGet(&device, 0));
  CUcontext primary{};
  cuda_check(cuDevicePrimaryCtxRetain(&primary, device));
  std::size_t free_bytes{};
  std::size_t total_bytes{};
  {
    CurrentContext current{primary};
    cuda_check(cuMemGetInfo(&free_bytes, &total_bytes));
  }
  cuda_check(cuDevicePrimaryCtxRelease(device));
  std::uint64_t const headroom = std::min<std::uint64_t>(
      std::max<std::uint64_t>(total_bytes / 8, 2048 * kMiB), free_bytes / 2);
  std::uint64_t const budget = (free_bytes - headroom) / kMiB * kMiB;
  CHECK(budget != 0, "device 0 has no free memory");
  ContextResources resources;
  resources.maximum_rows = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  resources.input_device_bytes = budget;
  resources.spatial_device_bytes = budget;
  resources.relational_device_bytes = budget;
  // A smaller relational budget pages the join into smaller frames.
  if (auto const* mib = std::getenv("CUGEO_GEOMETRY_CUDF_PROBE_RELATIONAL_MIB")) {
    resources.relational_device_bytes = std::stoull(mib) * kMiB;
  }
  resources.export_device_bytes = budget;
  resources.composite_device_bytes = budget;
  return resources;
}

}

int main(int argc, char** argv) {
  CHECK(argc >= 3, "usage: %s <sf dir> <ordered|tolerance|q5|q5-generic> [reps]",
        argv[0]);
  std::string const root = argv[1];
  std::string const mode = argv[2];
  bool const ordered = mode == "ordered";
  bool const q5_generic = mode == "q5-generic";
  bool const q5 = mode == "q5" || q5_generic;
  CHECK(ordered || q5 || mode == "tolerance", "unknown mode %s", mode.c_str());
  int const reps = argc > 3 ? std::stoi(argv[3]) : 3;
  auto const env_flag = [](char const* name) {
    auto const* value = std::getenv(name);
    return value != nullptr && std::string{value} == "1";
  };
  std::int64_t const threshold =
      std::getenv("CUGEO_GEOMETRY_CUDF_PROBE_HAVING") != nullptr ? std::stoll(std::getenv("CUGEO_GEOMETRY_CUDF_PROBE_HAVING")) : 5;
  bool const ascending = env_flag("CUGEO_GEOMETRY_CUDF_PROBE_ASC");
  bool const month_key = !env_flag("CUGEO_GEOMETRY_CUDF_PROBE_NO_MONTH");
  cuda_check(cuInit(0));
  Context context{development_resources()};
  // CUGEO_GEOMETRY_CUDF_PROBE_STREAM=1 streams the trip input file by file
  // (q5 / q5-generic), loading each file only when the stream asks.
  bool const stream_trips = env_flag("CUGEO_GEOMETRY_CUDF_PROBE_STREAM");
  std::vector<std::string> trip_files;
  if (stream_trips) {
    for (auto const& entry : std::filesystem::directory_iterator(root + "/trip")) {
      trip_files.push_back(entry.path().string());
    }
    std::sort(trip_files.begin(), trip_files.end());
    CHECK(!trip_files.empty(), "no trip files");
  }
  auto trip = load(context, stream_trips ? trip_files.front() : root + "/trip", "trip", "trip_rows",
                   {"t_custkey", "t_fare", "t_pickuptime", "t_dropoffloc"}, 100);
  auto customer = load(context, root + "/customer", "customer", "customer_rows",
                       {"c_custkey", "c_name"}, 200);
  Loaded q5_trip;
  if (q5) q5_trip = import_q5_trips(context, trip);
  // SpatialBench Q5 as a stage program: the EQUI_JOIN / AGGREGATE / FILTER /
  // PROJECT composition (plus TOP_K for q5-generic).
  auto const q5_program = [&](StageProgramBuilder& b) {
    auto const& trip = q5_trip;
    auto const t = b.read("trip", "trip_rows",
                          {trip.field(0, "t_custkey"),
                           trip.field(2, "t_pickuptime"),
                           trip.field(3, "t_dropoffloc")});
    auto const c = b.read("customer", "customer_rows",
                          {customer.field(0, "c_custkey"),
                           customer.field(1, "c_name")});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined = b.join(
        t, c,
        sb::compare(b, "core:equal", "int64",
                    {b.field_in(t, trip.id(0)), b.field_in(c, customer.id(0))}),
        CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const month = sb::date_trunc(b, "month", b.field_in(joined, trip.id(2)));
    auto const dropoff =
        sb::geom_from_wkb(b, b.field_in(joined, trip.id(3)), sb::kPointFamily);
    auto collected_type = b.occurrence_type(dropoff);
    collected_type.nullable = true;
    std::vector<std::uint64_t> keys{b.field_in(joined, customer.id(0)),
                                    b.field_in(joined, customer.id(1))};
    std::vector<sb::FieldSpec> outputs{{900, "c_custkey", customer.types[0]},
                                       {901, "customer_name", customer.types[1]}};
    if (month_key) {
      keys.push_back(month);
      outputs.push_back({902, "pickup_month", b.occurrence_type(month)});
    }
    outputs.push_back({903, "collected", collected_type});
    outputs.push_back({904, "dropoff_count", sb::int64(false)});
    auto const aggregate = b.aggregate(joined, keys,
                                       {{sb::AggKind::COLLECT, dropoff, collected_type},
                                        {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                       outputs);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const grouped = b.filter(aggregate, sb::compare(b, "core:less_than", "int64",
                                            {b.literal(sb::int64(false), true, threshold),
                                             b.field_in(aggregate, 904)}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> items{b.field_in(grouped, 900), b.field_in(grouped, 901)};
    std::vector<sb::FieldSpec> projected{{910, "c_custkey", customer.types[0]},
                                         {911, "customer_name", customer.types[1]}};
    if (month_key) {
      items.push_back(b.field_in(grouped, 902));
      projected.push_back({912, "pickup_month", b.occurrence_type(month)});
    }
    std::uint64_t hull{};
    items.push_back(sb::hull_area(b, b.field_in(grouped, 903), &hull));
    b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, aggregate, hull);
    projected.push_back({913, "monthly_travel_hull_area", sb::float64(true)});
    items.push_back(b.field_in(grouped, 904));
    projected.push_back({914, "dropoff_count", sb::int64(false)});
    auto const rows = b.project(grouped, items, projected);
    if (!q5_generic) {
      b.result(rows);
      return;
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    std::vector<sb::KeySpec> order{{b.field_in(rows, 913), !ascending, !ascending},
                                   {b.field_in(rows, 910), false, false}};
    if (month_key) order.push_back({b.field_in(rows, 912), false, false});
    b.result(b.top_k(rows, order, 100));
  };
  auto const program = [&](StageProgramBuilder& b) {
    if (q5) return q5_program(b);
    auto const t = b.read("trip", "trip_rows",
                          {trip.field(0, "t_custkey"),
                           trip.field(1, "t_fare")});
    auto const c = b.read("customer", "customer_rows",
                          {customer.field(0, "c_custkey")});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined = b.join(
        t, c,
        sb::compare(b, "core:equal", "int64",
                    {b.field_in(t, trip.id(0)), b.field_in(c, customer.id(0))}),
        CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const fare = sb::to_float64(b, b.field_in(joined, trip.id(1)));
    b.result(b.aggregate(
        joined, {b.field_in(joined, customer.id(0))},
        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
         {ordered ? sb::AggKind::AVG_ORDERED : sb::AggKind::AVG, fare, sb::float64(true)}},
        {{900, "c_custkey", customer.types[0]},
         {901, "trips", sb::int64(false)},
         {902, "avg_fare", sb::float64(true)}}));
  };
  std::vector<double> times;
  std::uint64_t groups{};
  stage::StageRuntimeTestHooks hooks;
  if (auto const* rows = std::getenv("CUGEO_GEOMETRY_CUDF_PROBE_MERGE_ROWS")) {
    hooks.merge_rows = std::stoull(rows);
  }
  // Hull state knobs (StageRuntimeTestHooks): partition bits, spill ranges,
  // finish ranges, injected headroom, finish batch rows, partition after N
  // frames, range byte limit, the bytes floor under it.
  auto knob = [](char const* name) -> std::uint64_t {
    auto const* v = std::getenv(name);
    return v != nullptr ? std::stoull(v, nullptr, 0) : 0;
  };
  hooks.hull_partition_bits = static_cast<std::uint32_t>(knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_BITS"));
  hooks.hull_spill_ranges = knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_SPILL");
  hooks.hull_finish_ranges = knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_FINISH");
  hooks.hull_device_headroom = knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_HEADROOM");
  hooks.hull_finish_batch_rows = knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_BATCH");
  hooks.hull_partition_after = knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_AFTER");
  hooks.hull_range_bytes = knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_RANGE");
  hooks.hull_bytes_floor = knob("CUGEO_GEOMETRY_CUDF_PROBE_HULL_FLOOR");
  stage::set_stage_runtime_test_hooks(&hooks);
  std::uint64_t relational_peak{};
  double load_ms{};
  std::uint64_t loaded_rows{};
  Chunks stream;
  if (stream_trips) {
    CHECK(q5, "CUGEO_GEOMETRY_CUDF_PROBE_STREAM needs q5 or q5-generic");
    auto const* total = std::getenv("CUGEO_GEOMETRY_CUDF_PROBE_TRIP_ROWS");
    CHECK(total != nullptr, "CUGEO_GEOMETRY_CUDF_PROBE_STREAM needs CUGEO_GEOMETRY_CUDF_PROBE_TRIP_ROWS");
    stream.input_id = "trip";
    stream.tables.assign(trip_files.size(), nullptr);
    stream.tables.front() = q5_trip.table;
    stream.firsts.assign(trip_files.size(), 0);
    stream.total_rows = std::stoull(total);
    auto const first_rows = table_rows(q5_trip.table);
    stream.loader = [&, first_rows](std::size_t index, std::uint64_t* first) -> cugeo_geometry_cudf_table* {
      auto const begin = std::chrono::steady_clock::now();
      if (index == 1) loaded_rows = first_rows;
      auto raw = load(context, trip_files[index], "trip", "trip_rows",
                      {"t_custkey", "t_fare", "t_pickuptime", "t_dropoffloc"}, 100);
      auto imported = import_q5_trips(context, raw);
      cugeo_geometry_cudf_table_release(raw.table);
      *first = loaded_rows;
      loaded_rows += table_rows(imported.table);
      load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                     .count();
      return imported.table;
    };
  }
  {
    Executor executor{context};
    for (int i = 0; i <= reps; ++i) {
      StageProgramBuilder b;
      program(b);
      load_ms = 0;
      auto const start = std::chrono::steady_clock::now();
      auto const run = executor.run(
          b, {{"trip", q5 ? q5_trip.table : trip.table}, {"customer", customer.table}},
          stream_trips ? &stream : nullptr);
      auto const ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count() -
                      load_ms;
      if (stream_trips) {
        std::printf("run %d: streamed %zu files, %llu rows, chunk load+import %.1f ms (excluded)\n",
                    i, trip_files.size(), static_cast<unsigned long long>(loaded_rows), load_ms);
      }
      CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "run: %d %s", run.status, run.message.c_str());
      groups = run.result->rows;
      {
        std::uint64_t digest = 1469598103934665603ULL;
        auto mix = [&](std::vector<std::uint8_t> const& bytes) {
          for (auto const byte : bytes) digest = (digest ^ byte) * 1099511628211ULL;
        };
        for (auto const& column : run.result->columns) {
          mix(column.values);
          mix(column.chars);
          mix(column.validity);
        }
        std::printf("run %d: result digest %016llx\n", i, static_cast<unsigned long long>(digest));
      }
      if (i > 0) times.push_back(ms);  // run 0 warms up
      relational_peak = std::max(relational_peak, hooks.relational_peak_bytes);
      std::printf("run %d: %.1f ms, %llu groups, relational peak %.1f MiB, spatial peak growth "
                  "%.1f MiB, hull reductions %llu\n",
                  i, ms, static_cast<unsigned long long>(groups),
                  static_cast<double>(hooks.relational_peak_bytes) / kMiB,
                  static_cast<double>(hooks.spatial_peak_growth_bytes) / kMiB,
                  static_cast<unsigned long long>(hooks.hull_reductions));
      std::printf("run %d: partition bits %llu, spilled rows %llu "
                  "(%.1f MiB), finish ranges %llu, splits %llu, deepest range %llu bits\n",
                  i, static_cast<unsigned long long>(hooks.hull.partition_bits),
                  static_cast<unsigned long long>(hooks.hull.spilled_rows),
                  static_cast<double>(hooks.hull.spilled_bytes) / kMiB,
                  static_cast<unsigned long long>(hooks.hull.finish_ranges),
                  static_cast<unsigned long long>(hooks.hull.splits),
                  static_cast<unsigned long long>(hooks.hull.max_depth));
    }
  }
  stage::set_stage_runtime_test_hooks(nullptr);
  std::sort(times.begin(), times.end());
  std::printf("%s median of %zu warm runs: %.1f ms (%llu groups), relational peak %.1f MiB\n",
              q5 ? "Q5" : ordered ? "ORDERED" : "TOLERANCE", times.size(), times[times.size() / 2],
              static_cast<unsigned long long>(groups),
              static_cast<double>(relational_peak) / kMiB);
  cugeo_geometry_cudf_table_release(customer.table);
  if (q5) cugeo_geometry_cudf_table_release(q5_trip.table);
  cugeo_geometry_cudf_table_release(trip.table);
  return 0;
}
