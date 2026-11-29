// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cugeo/geometry/cudf/api.h"
#include "support/native_test_context.hpp"
#include "support/source_rows.hpp"
#include "support/decode_rejections.hpp"
#include "native_table_state.hpp"
#include "table_records.hpp"
#include <cudf/interop.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace cugeo::geometry::cudf::test::source_rows;
using cugeo::geometry::cudf::test::download;
struct IoCacheCleanup {
  ~IoCacheCleanup() {
    std::uint64_t released{};
    auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(cugeo_geometry_cudf_io_pinned_cache_trim(0, &released, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
};
void arrow_null_counts(cugeo::geometry::cudf::test::NativeContext const& context, cugeo_geometry_cudf_table* table) {
  auto& native = *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
  auto scope = native.primary_scope();
  auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
  auto const& state = *static_cast<cugeo::geometry::cudf::detail::NativeTableState*>(table->native_state());
  // Whole-column views preserve cached counts; row slices and imports can recount them.
  auto array = ::cudf::to_arrow_device(state.table_view(), stream, native.input_resource());
  if (array->sync_event) assert(cudaEventSynchronize(*static_cast<cudaEvent_t*>(array->sync_event)) == cudaSuccess);
  for (std::int64_t i = 0; i < array->array.n_children; ++i)
    std::cout << "Z " << i << ' ' << array->array.children[i]->null_count << '\n';
  array.reset(); scope.finish();
}
std::uint64_t used(cugeo_geometry_cudf_context* context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  check(cugeo_geometry_cudf_context_get_device_memory(context, &info, &diag), diag); return info.used_bytes;
}
void read_file(cugeo::geometry::cudf::test::NativeContext const& context, std::uint64_t baseline,
               std::vector<std::string> const& args) {
  if (args.size() < 5) throw std::runtime_error("file layer first count geometry [fields]");
  std::string path = args[0], layer = args[1], mode = args[4];
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geopackage_source_desc); desc.path = bytes(path); desc.layer = bytes(layer);
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); cugeo_geometry_cudf_geopackage_source* source{};
  auto status = cugeo_geometry_cudf_geopackage_source_open(context.value, &desc, &source, &diag);
  if (status) {
    assert(source == nullptr && used(context.value) == baseline);
    std::cerr << diag.message << '\n'; std::cout << "STATUS " << status << '\n'; return;
  }
  cugeo_geometry_cudf_geopackage_source_retain(source);
  cugeo_geometry_cudf_geopackage_source_release(source);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geopackage_source_info);
  check(cugeo_geometry_cudf_geopackage_source_get_info(source, &info, &diag), diag);
  for (std::uint64_t i = 0; i < info.column_count; ++i) {
    auto field = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    check(cugeo_geometry_cudf_geopackage_source_get_column_info(source, i, &field, &diag), diag);
    std::cout << "M " << i << ' ' << field.logical_type << ' ' << field.is_geometry << ' '
              << hex(field.name.data, field.name.size) << '\n';
  }
  std::cout << "S " << info.srid << ' ' << info.source_srs_id << ' ' << hex(info.crs.data, info.crs.size) << '\n';
  if (mode == "changed") {
    std::ofstream update(path, std::ios::app);
    update << '\n'; update.close();
    assert(update);
  }
  if (mode == "sidecar") { std::ofstream sidecar(path + "-wal"); sidecar.close(); assert(sidecar); }
  bool admit = mode == "admit";
  bool geometry = mode == "1" || mode == "repeat" || mode == "wrong-srid" || admit;
  std::vector<std::string> names(args.begin() + 5, args.end());
  std::vector<cugeo_geometry_cudf_bytes> fields;
  for (auto const& name : names) fields.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = fields.size(); projection.columns = fields.empty() ? nullptr : fields.data();
  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = std::stoull(args[2]);
  range.row_count = args[3] == "all" ? info.row_count : std::stoull(args[3]);
  cugeo_geometry_cuda_geometry_identity identity{}; identity.hi = 41; identity.lo = 93; identity.srid = mode == "wrong-srid" ? info.srid + 1 : info.srid;
  auto geometry_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  void* decoded{}; cugeo_geometry_cudf_table* table{};
  auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  status = cugeo_geometry_cudf_geopackage_source_read(source, &projection, &range, geometry ? CUGEO_GEOMETRY_CUDA_ANY : 0,
      geometry ? &identity : nullptr, admit ? CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED : 0,
      admit ? &rejections : nullptr, &table, geometry ? &decoded : nullptr,
      geometry ? &geometry_info : nullptr, &diag);
  if (!status && mode == "repeat") {
    cugeo_geometry_cudf_table_release(table); cugeo_geometry_cudf_spatial_geometry_release(decoded); table = nullptr; decoded = nullptr;
    status = cugeo_geometry_cudf_geopackage_source_read(source, &projection, &range, CUGEO_GEOMETRY_CUDA_ANY, &identity, 0, nullptr, &table, &decoded, &geometry_info, &diag);
  }
  cugeo_geometry_cudf_geopackage_source_release(source);
  if (status) {
    assert(cugeo::geometry::cudf::test::no_rejections(rejections));
    assert(!table && !decoded && used(context.value) == baseline);
    std::cerr << diag.message << '\n'; std::cout << "STATUS " << status << '\n'; return;
  }
  if (admit) {
    std::vector<std::uint8_t> rejected(range.row_count);
    if (rejections.rejected_rows) {
      assert(rejections.status == CUGEO_GEOMETRY_CUDF_IO_ERROR);
      rejected = cugeo::geometry::cudf::test::take_rejection_mask(rejections);
    } else assert(cugeo::geometry::cudf::test::no_rejections(rejections));
    for (std::size_t row = 0; row < rejected.size(); ++row)
      std::cout << "R " << row << ' ' << (rejected[row] != 0) << '\n';
  }
  auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  check(cugeo_geometry_cudf_table_get_info(table, &table_info, &diag), diag);
  assert(table_info.row_count == range.row_count && table_info.column_count == fields.size());
  for (std::size_t i = 0; i < fields.size(); ++i) {
    cells(table, i);
    if (std::getenv("CUGEO_GPKG_EXPECT_INT64_OFFSETS")) {
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
      check(cugeo_geometry_cudf_table_borrow_column_cuda(table, i, &view, &diag), diag);
      if (view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && view.chars_bytes) assert(view.offset_width == 8);
    }
  }
  if (!fields.empty()) arrow_null_counts(context, table);
  cugeo_geometry_cudf_table_release(table);
  if (geometry) {
    assert(decoded && geometry_info.rows == range.row_count);
    if (range.row_count) {
      cugeo_geometry_cuda_context* spatial{}; check(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context.value, &spatial, &diag), diag);
      auto context_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
      check(cugeo_geometry_cudf_context_get_info(context.value, &context_info, &diag), diag);
      auto stream = reinterpret_cast<cudaStream_t>(context_info.execution_stream);
      void* points{}; void* validity{};
      assert(cudaMalloc(&points, range.row_count * sizeof(std::int32_t)) == cudaSuccess);
      assert(cudaMalloc(&validity, range.row_count) == cudaSuccess);
      auto measure = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_measure_desc);
      measure.measure = CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS;
      measure.values = points; measure.values_bytes = range.row_count * sizeof(std::int32_t);
      measure.valid = static_cast<std::uint8_t*>(validity); measure.valid_bytes = range.row_count;
      measure.cuda_context = reinterpret_cast<CUcontext>(context_info.cuda_context);
      measure.producer_stream = reinterpret_cast<CUstream>(context_info.execution_stream);
      measure.device_ordinal = context_info.device_ordinal;
      auto sd = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
      if (cugeo_geometry_cuda_geometry_measure_device(spatial, static_cast<cugeo_geometry_cuda_geometry*>(decoded), &measure, nullptr, &sd))
        throw std::runtime_error(sd.message);
      auto counts = download<std::int32_t>(points, range.row_count, stream);
      auto present = download(validity, range.row_count, stream);
      for (std::uint64_t row = 0; row < range.row_count; ++row)
        std::cout << "N " << row << ' ' << (present[row] ? std::to_string(counts[row]) : "-") << '\n';
      assert(cudaFree(points) == cudaSuccess);
      assert(cudaFree(validity) == cudaSuccess);
      assert(cudaStreamSynchronize(stream) == cudaSuccess);
      auto output = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
      output.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB; output.row_count = range.row_count;
      ArrowSchema schema{}; ArrowDeviceArray array{};
      auto result = cugeo_geometry_cuda_geometry_export_arrow_device(spatial, static_cast<cugeo_geometry_cuda_geometry*>(decoded), &output, &schema, &array, nullptr, nullptr, &sd);
      if (result) throw std::runtime_error(sd.message);
      cugeo_geometry_cudf_spatial_geometry_release(decoded); decoded = nullptr;
      if (array.sync_event) assert(cudaEventSynchronize(*static_cast<cudaEvent_t*>(array.sync_event)) == cudaSuccess);
      auto offsets = download<std::int64_t>(array.array.buffers[1], array.array.length + 1);
      auto data = download(array.array.buffers[2], offsets.back());
      std::vector<std::uint8_t> mask;
      if (array.array.buffers[0]) mask = download(array.array.buffers[0], (array.array.length + 7) / 8);
      for (std::int64_t row = 0; row < array.array.length; ++row)
        std::cout << "G " << row << ' ' << (valid(mask, row) ? hex(data.data() + offsets[row], offsets[row + 1] - offsets[row]) : "-") << '\n';
      array.array.release(&array.array); schema.release(&schema);
    }
    if (decoded) cugeo_geometry_cudf_spatial_geometry_release(decoded);
  }
  assert(used(context.value) == baseline);
  std::cout << "PASS\n";
}
}
// Reads one request per stdin line: tab-separated file, layer, first, count, mode and fields.
// Each request's output ends with an END line, flushed, so a caller sees the file it stopped in.
int main() try {
  IoCacheCleanup cleanup;
  cugeo::geometry::cudf::test::NativeContextResources resources;
  if (auto limit = std::getenv("GPKG_TEST_INPUT_BYTES")) resources.input_device_bytes = std::stoull(limit);
  if (auto limit = std::getenv("GPKG_TEST_MAX_ROWS")) resources.maximum_rows = std::stoull(limit);
  cugeo::geometry::cudf::test::NativeContext context{resources};
  auto baseline = used(context.value);
  for (std::string line; std::getline(std::cin, line);) {
    std::vector<std::string> args;
    for (std::size_t at = 0, end = 0; end != std::string::npos; at = end + 1)
      args.push_back(line.substr(at, (end = line.find('\t', at)) - at));
    read_file(context, baseline, args);
    std::cout << "END" << std::endl;
  }
} catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
