// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_support.hpp"
#include "support/host_io.hpp"
#include "../../cuda/tests/sdk/wkb_result_fixture.hpp"
#include "../../cuda/tests/sdk/geometry_spans.hpp"
#include "../../cuda/tests/sdk/host_allocator.hpp"
#include "cugeo/geometry/cuda/cuda_interop/geometry_export.h"

namespace {
namespace wire = wkb_result_fixture;
struct Record {
  std::int32_t srid;
  char const* input;
  std::array<char const*, 4> outputs;  // ST_AsBinary NDR, XDR; ST_AsEWKB NDR, XDR
};
#include "wkb_storage_records.hpp"

bool present(wire::Point const& point) {
  double x, y;
  std::memcpy(&x, &point[0], sizeof(x));
  std::memcpy(&y, &point[1], sizeof(y));
  return !(std::isnan(x) && std::isnan(y));
}

// Adds `tree`'s leaf parts, rings and vertices to `shape` as the SDK's WKB
// walk counts them (an EMPTY Point has no vertex); true when a leaf is
// nonempty.
bool count(wire::Tree const& tree, cugeo_geometry_cuda_geometry_desc& shape) {
  bool nonempty = false;
  wire::visit(tree, [&](auto const&, wire::Tree const& t) {
    if (t.family > 3)
      return;
    ++shape.parts;
    if (t.family == 1) {
      auto const kept = present(t.rings.front().front());
      shape.vertices += kept;
      nonempty = nonempty || kept;
      return;
    }
    if (t.family == 3)
      shape.rings += t.rings.size();
    for (auto const& line : t.rings)
      shape.vertices += line.size();
    nonempty = nonempty || (t.family == 3 ? !t.rings.empty() : !t.rings.front().empty());
  });
  return nonempty;
}

void fallback(Context const& context, cugeo_geometry_cuda_geometry_desc shape, std::uint32_t family_mask,
              CUstream producer, std::vector<Record const*> const& rows, std::int32_t srid) {
  cugeo::geometry::cuda::test::HostAllocator allocator;
  auto callbacks = allocator.callbacks();
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.owned_device_bytes = 512 * kMiB;
  options.host_output_bytes = kMiB;
  options.output_rows = 1024;
  options.point_tile = 128;
  options.work_per_launch = 128;
  options.device_allocator = &callbacks;
  auto sdk = cugeo::geometry::cuda::create_context(options);
  auto fill = cugeo::geometry::cuda::sdk_test::fill_shape(shape, {family_mask, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY}, context.cuda(),
                                                producer, context.info.device_ordinal);
  cugeo_geometry_cuda_geometry* geometry{};
  auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CHECK(cugeo_geometry_cuda_geometry_fill_device(sdk.get(), &fill, cugeo::geometry::cuda::sdk_test::fill_from_spans, &shape,
                                   &geometry, nullptr, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "fallback fill: %s", diag.message);
  cugeo::geometry::cuda::geometry owned(geometry);
  CUstream consumer{};
  cuda_check(cuStreamCreate(&consumer, CU_STREAM_NON_BLOCKING));
  std::unique_ptr<std::remove_pointer_t<CUstream>, decltype(&cuStreamDestroy)> consumer_owner(consumer, cuStreamDestroy);
  for (std::size_t k = 0; k < 4; ++k) {
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
    request.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
    request.row_count = rows.size();
    request.flags = (k >= 2 ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB : 0) |
                    (k % 2 ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN : 0);
    std::size_t requests = 0;
    for (bool refuse : {false, true}) {
      if (refuse) {
        allocator.refuse_request = allocator.requested().size();
        auto const before = allocator.refusals.load();
        ArrowSchema rejected_schema{};
        ArrowDeviceArray rejected_array{};
        auto rejected_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_export_info>();
        auto rejected_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        auto rejected_diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const rejected = cugeo_geometry_cuda_geometry_export_arrow_device(sdk.get(), geometry, &request, &rejected_schema,
                                                                 &rejected_array, &rejected_info, &rejected_stats,
                                                                 &rejected_diag);
        allocator.refuse_request = UINT64_MAX;
        CHECK(rejected == CUGEO_GEOMETRY_CUDA_CAPACITY && !rejected_schema.release && !rejected_array.array.release &&
                  allocator.refusals.load() != before, "mandatory export allocation refusal");
      }
      auto const first = allocator.requested().size();
      auto const refusals = allocator.refusals.load();
      if (refuse) allocator.refuse_request = first + requests - 1;
      ArrowSchema schema{};
      ArrowDeviceArray array{};
      auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_export_info>();
      auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      auto const status = cugeo_geometry_cuda_geometry_export_arrow_device(sdk.get(), geometry, &request, &schema,
                                                              &array, &info, &stats, &diag);
      allocator.refuse_request = UINT64_MAX;
      CHECK(status == CUGEO_GEOMETRY_CUDA_SUCCESS && schema.release && array.array.release && !array.sync_event,
            "SRID %d output %zu fallback %d: status %d %s", srid, k, refuse, status, diag.message);
      if (!refuse) {
        requests = allocator.requested().size() - first;
        CHECK(requests != 0, "export reached allocator");
      } else {
        CHECK(allocator.refusals.load() != refusals, "optional copy workspace declined");
      }
      using cugeo::geometry::cudf::test::DeviceValues;
      auto const [offsets, payload, validity] = cugeo::geometry::cudf::test::download_all(
          reinterpret_cast<cudaStream_t>(consumer), DeviceValues<std::int64_t>{array.array.buffers[1], rows.size() + 1},
          DeviceValues<std::uint8_t>{array.array.buffers[2], info.payload_bytes},
          DeviceValues<std::uint8_t>{array.array.buffers[0], array.array.buffers[0] ? (rows.size() + 7) / 8 : 0});
      for (std::size_t row = 0; row < rows.size(); ++row) {
        auto const want = unhex(rows[row]->outputs[k]);
        bool const valid = !array.array.buffers[0] || (validity[row / 8] & (1u << (row % 8)));
        CHECK(valid == want.has_value(), "SRID %d row %zu output %zu validity", srid, row, k);
        if (!want) continue;
        CHECK(offsets[row] >= 0 && offsets[row + 1] >= offsets[row] &&
                  std::uint64_t(offsets[row + 1]) <= payload.size(), "output bounds");
        CHECK(std::vector<std::uint8_t>(payload.begin() + offsets[row], payload.begin() + offsets[row + 1]) == *want,
              "SRID %d row %zu output %zu fallback %d differs from PostGIS", srid, row, k, refuse);
      }
      schema.release(&schema);
      array.array.release(&array.array);
    }
  }
}

// Imports the records of column SRID `srid` as one CUGEO_GEOMETRY_CUDA_WKB column and
// checks every row of the four outputs; returns the rows checked.
std::size_t imported(Context const& context, std::int32_t srid) {
  std::vector<Record const*> rows;
  std::vector<std::uint8_t> payload, states, dimensions, families;
  std::vector<std::int64_t> offsets{0};
  std::vector<std::optional<std::int64_t>> ids;
  auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  shape.kind = CUGEO_GEOMETRY_CUDA_WKB;
  auto const version = next_identity();
  shape.identity.hi = version.hi;
  shape.identity.lo = version.lo;
  shape.identity.srid = srid;
  std::uint32_t family_mask = 0;
  for (auto const& record : records) {
    if (record.srid != srid)
      continue;
    rows.push_back(&record);
    auto const tree = wire::decode(record.input);
    auto const bytes = unhex(record.input);
    if (bytes)
      payload.insert(payload.end(), bytes->begin(), bytes->end());
    offsets.push_back(payload.size());
    auto state = CUGEO_GEOMETRY_CUDA_NULL;
    if (tree) {
      family_mask |= 1u << (tree->family - 1);
      state = count(*tree, shape) ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
    }
    states.push_back(state);
    dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    families.push_back(tree ? tree->family : 0);
    ids.emplace_back(ids.size());
  }
  CHECK(!rows.empty(), "imported records of SRID %d", srid);
  shape.rows = states.size();
  shape.states = states.data();
  shape.states_bytes = states.size();
  shape.dimensions = dimensions.data();
  shape.dimensions_bytes = dimensions.size();
  shape.families = families.data();
  shape.families_bytes = families.size();
  shape.wkb_offsets = offsets.data();
  shape.wkb_offsets_bytes = offsets.size() * 8;
  shape.wkb_payload = payload.data();
  shape.wkb_payload_bytes = payload.size();
  CurrentContext current(context.cuda());
  CUstream producer{};
  cuda_check(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING));
  std::unique_ptr<std::remove_pointer_t<CUstream>, decltype(&cuStreamDestroy)> stream(producer,
                                                                                      cuStreamDestroy);
  fallback(context, shape, family_mask, producer, rows, srid);
  auto fill = cugeo::geometry::cuda::sdk_test::fill_shape(shape, {family_mask, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY}, context.cuda(),
                                                producer, context.info.device_ordinal);
  Decoded decoded;
  decoded.version = version;
  auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CHECK(cugeo_geometry_cuda_geometry_fill_device(context.spatial, &fill, cugeo::geometry::cuda::sdk_test::fill_from_spans, &shape,
                                   &decoded.geometry, nullptr, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "fill imported WKB of SRID %d: %s", srid, diag.message);
  CHECK(cugeo_geometry_cuda_geometry_get_info(context.spatial, decoded.geometry, &decoded.info, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
            decoded.info.kind == CUGEO_GEOMETRY_CUDA_WKB,
        "imported WKB info: %s", diag.message);
  TableImport table(context, rows.size());
  table.fixed<std::int64_t>(1, "id", sb::int64(false), ids);
  table.geometry(2, "g", true, decoded, srid);
  auto* input = table.import("imported", "imported-rows");
  std::unique_ptr<cugeo_geometry_cudf_table, decltype(&cugeo_geometry_cudf_table_release)> owned(input, cugeo_geometry_cudf_table_release);
  StageProgramBuilder b;
  auto read = b.read("imported", "imported-rows",
                     {{1, "id", sb::int64(false)}, {2, "g", sb::geometry(family_mask, true, true, srid)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const g = b.field_in(read, 2);
  auto const type = sb::binary(true);
  b.result(b.project(
      read,
      {b.field_in(read, 1), b.call("spatial:as_binary", "geometry", {g}, type),
       b.call("spatial:as_binary", "geometry_text", {g, b.literal_text("XDR")}, type),
       b.call("spatial:as_ewkb", "geometry", {g}, type),
       b.call("spatial:as_ewkb", "geometry_text", {g, b.literal_text("XDR")}, type)},
      {{3, "id", sb::int64(false)}, {4, "b", type}, {5, "bx", type}, {6, "e", type}, {7, "ex", type}}));
  Executor executor(context);
  auto output = executor.run(b, {{"imported", input}});
  CHECK(output.status == CUGEO_GEOMETRY_CUDF_SUCCESS && output.result && output.result->rows == rows.size(),
        "SRID %d: status %d %s", srid, output.status, output.message.c_str());
  static char const* names[] = {"ST_AsBinary", "ST_AsBinary XDR", "ST_AsEWKB", "ST_AsEWKB XDR"};
  auto const& columns = output.result->columns;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    CHECK(columns[0].integer(row) == std::int64_t(row), "original row order");
    for (std::size_t k = 0; k < 4; ++k) {
      auto const want = unhex(rows[row]->outputs[k]);
      auto const& column = columns[k + 1];
      CHECK(column.valid(row) == want.has_value(), "SRID %d row %zu %s validity", srid, row, names[k]);
      if (!want)
        continue;
      auto const begin = column.chars.begin() + column.offsets.at(row);
      auto const end = column.chars.begin() + column.offsets.at(row + 1);
      CHECK(std::vector<std::uint8_t>(begin, end) == *want, "SRID %d row %zu %s differs from PostGIS: input %s",
            srid, row, names[k], rows[row]->input);
    }
  }
  return rows.size();
}
}

int main() {
  cuda_check(cuInit(0));
  Context context;
  auto const checked = imported(context, 0) + imported(context, 4326);
  CHECK(checked == std::size(records), "%zu of %zu records checked", checked, std::size(records));
  std::printf("imported WKB storage output PASS (%zu rows)\n", checked);
}
