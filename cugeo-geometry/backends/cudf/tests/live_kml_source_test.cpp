// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cugeo/geometry/cudf/api.h"
#include "kml_format.hpp"
#include "support/native_test_context.hpp"
#include "support/source_rows.hpp"
#include "support/decode_rejections.hpp"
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
// With CUGEO_KML_WORK_METER set, counts the steps of the KML device passes and the source bytes the host
// catalog decodes in one open.
struct WorkMeter {
  unsigned long long* steps{};
  std::uint64_t host{};
  WorkMeter() {
    if (!std::getenv("CUGEO_KML_WORK_METER")) return;
    void* allocated{};
    assert(cudaMalloc(&allocated, sizeof(*steps)) == cudaSuccess);
    steps = static_cast<unsigned long long*>(allocated);
    assert(cudaMemset(steps, 0, sizeof(*steps)) == cudaSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    cugeo::geometry::cudf::detail::kml::work_meter = steps;
    cugeo::geometry::cudf::detail::kml::host_work_meter = &host;
  }
  ~WorkMeter() {
    if (!steps) return;
    cugeo::geometry::cudf::detail::kml::work_meter = nullptr;
    cugeo::geometry::cudf::detail::kml::host_work_meter = nullptr;
    assert(cudaFree(steps) == cudaSuccess);
  }
  void print() const {
    if (!steps) return;
    unsigned long long value{};
    assert(cudaMemcpy(&value, steps, sizeof(value), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::cout << "W " << value + host << '\n';
  }
};
std::uint64_t used(cugeo_geometry_cudf_context* context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  check(cugeo_geometry_cudf_context_get_device_memory(context, &info, &diag), diag); return info.used_bytes;
}
}
int run(int argc, char** argv) try {
  if (argc < 6) throw std::runtime_error("file layer first count geometry [fields]");
  IoCacheCleanup cleanup;
  cugeo::geometry::cudf::test::NativeContext context;
  auto baseline = used(context.value);
  std::string path = argv[1], layer = argv[2], mode = argv[5];
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_kml_source_desc); desc.path = bytes(path); desc.layer = bytes(layer);
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); cugeo_geometry_cudf_kml_source* source{};
  WorkMeter meter;
  auto status = cugeo_geometry_cudf_kml_source_open(context.value, &desc, &source, &diag);
  meter.print();
  if (status) {
    assert(source == nullptr && used(context.value) == baseline);
    std::cerr << diag.message << '\n'; std::cout << "STATUS " << status << '\n'; return 0;
  }
  cugeo_geometry_cudf_kml_source_retain(source);
  cugeo_geometry_cudf_kml_source_release(source);
  if (mode == "changed") {
    std::ofstream update(path, std::ios::app);
    update << '\n'; update.close();
    assert(update);
  }
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_kml_source_info);
  check(cugeo_geometry_cudf_kml_source_get_info(source, &info, &diag), diag);
  for (std::uint64_t i = 0; i < info.column_count; ++i) {
    auto field = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    check(cugeo_geometry_cudf_kml_source_get_column_info(source, i, &field, &diag), diag);
    std::cout << "M " << i << ' ' << field.logical_type << ' ' << field.is_geometry << ' '
              << hex(field.name.data, field.name.size) << '\n';
  }
  bool admit = mode == "admit";
  bool geometry = mode == "1" || admit;
  std::vector<std::string> names;
  for (int i = 6; i < argc; ++i) names.emplace_back(argv[i]);
  std::vector<cugeo_geometry_cudf_bytes> fields;
  for (auto const& name : names) fields.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = fields.size(); projection.columns = fields.empty() ? nullptr : fields.data();
  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = std::stoull(argv[3]);
  range.row_count = std::string(argv[4]) == "all" ? info.row_count : std::stoull(argv[4]);
  cugeo_geometry_cuda_geometry_identity identity{}; identity.hi = 41; identity.lo = 93; identity.srid = 4326;
  auto geometry_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  void* decoded{}; cugeo_geometry_cudf_table* table{};
  auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  status = cugeo_geometry_cudf_kml_source_read(source, &projection, &range, geometry ? CUGEO_GEOMETRY_CUDA_ANY : 0,
      geometry ? &identity : nullptr, admit ? CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED : 0,
      admit ? &rejections : nullptr, &table, geometry ? &decoded : nullptr,
      geometry ? &geometry_info : nullptr, &diag);
  cugeo_geometry_cudf_kml_source_release(source);
  if (status) {
    assert(cugeo::geometry::cudf::test::no_rejections(rejections));
    assert(!table && !decoded && used(context.value) == baseline);
    std::cerr << diag.message << '\n'; std::cout << "STATUS " << status << '\n'; return 0;
  }
  if (admit) {
    std::vector<std::uint8_t> rejected(range.row_count);
    if (rejections.rejected_rows) {
      assert(rejections.encoding == CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS);
      rejected = cugeo::geometry::cudf::test::take_rejection_mask(rejections);
    } else assert(cugeo::geometry::cudf::test::no_rejections(rejections));
    for (std::size_t row = 0; row < rejected.size(); ++row)
      std::cout << "R " << row << ' ' << unsigned(rejected[row]) << '\n';
  }
  auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  check(cugeo_geometry_cudf_table_get_info(table, &table_info, &diag), diag);
  assert(table_info.row_count == range.row_count && table_info.column_count == fields.size());
  for (std::size_t i = 0; i < fields.size(); ++i) {
    cells(table, i);
    if (std::getenv("CUGEO_KML_EXPECT_INT64_OFFSETS")) {
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
      check(cugeo_geometry_cudf_table_borrow_column_cuda(table, i, &view, &diag), diag);
      if (view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && view.chars_bytes) assert(view.offset_width == 8);
    }
  }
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
  return 0;
} catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
// With `--serve`, runs one request per stdin line, its arguments separated by tabs, and prints
// `END <exit code>` after each request's output; otherwise runs the one request of argv.
int main(int argc, char** argv) {
  if (argc != 2 || std::string(argv[1]) != "--serve") return run(argc, argv);
  for (std::string line; std::getline(std::cin, line);) {
    std::vector<std::string> words{argv[0]};
    for (std::size_t at = 0, end;; at = end + 1) {
      end = line.find('\t', at);
      words.push_back(line.substr(at, end == std::string::npos ? end : end - at));
      if (end == std::string::npos) break;
    }
    std::vector<char*> args;
    for (auto& word : words) args.push_back(word.data());
    auto const code = run(static_cast<int>(args.size()), args.data());
    std::cout << "END " << code << std::endl;
  }
}
