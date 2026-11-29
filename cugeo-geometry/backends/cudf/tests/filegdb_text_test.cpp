// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "support/filegdb_column_driver.hpp"
#include "support/host_io.hpp"
#include <optional>
#include <atomic>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

namespace {
std::atomic<bool> observe{false};
std::atomic<unsigned> readbacks{}, waits{};
void check(bool value, char const* message) {
  if (!value) throw std::runtime_error(message);
}
void length(std::vector<std::uint8_t>& bytes, std::size_t n) {
  do {
    auto byte = static_cast<std::uint8_t>(n & 127);
    n >>= 7;
    bytes.push_back(byte | (n ? 128 : 0));
  } while (n);
}
void wide_model(bool utf8, bool nul) {
  constexpr std::size_t fields = 21, rows = 35;
  fg::Schema schema;
  schema.layer_flags = utf8 ? 0x100 : 0;
  schema.nullable_fields = fields;
  fg::Field oid;
  oid.name = "OBJECTID"; oid.type = fg::FieldType::ObjectID; oid.width = 4;
  schema.fields.push_back(oid);
  std::vector<fg::FieldRequest> requests{{0, false}};
  for (std::size_t field = 0; field < fields; ++field) {
    fg::Field item;
    item.name = "field" + std::to_string(field);
    item.type = field + 1 == fields ? fg::FieldType::Binary : fg::FieldType::String;
    item.nullable = true; item.null_bit = field;
    schema.fields.push_back(item);
    requests.push_back({static_cast<std::uint32_t>(field + 1), false});
  }
  std::vector<std::vector<std::optional<std::string>>> expected(fields,
      std::vector<std::optional<std::string>>(rows));
  std::vector<std::uint8_t> bytes;
  std::vector<fg::RowSpan> spans;
  std::size_t invalid_at{};
  for (std::size_t row = 0; row < rows; ++row) {
    auto const begin = bytes.size();
    bytes.resize(begin + (fields + 7) / 8, 0);
    for (std::size_t field = 0; field < fields; ++field) {
      if (row == 1 || (row + field) % 5 == 0) {
        bytes[begin + field / 8] |= 1u << (field % 8);
        continue;
      }
      std::string value;
      if ((row + field) % 7 != 0) value = "field" + std::to_string(field) + "row" + std::to_string(row);
      if (field + 1 == fields) value = std::string("\0\xff\x80", 3);
      if (utf8 && field == 17) value += "\xc3\xa9\xf0\x9f\x8c\x8d";
      if (nul && field == 18 && row == 3) value += std::string("\0tail", 5);
      expected[field][row] = value;
      std::vector<std::uint8_t> encoded;
      for (auto byte : value) {
        encoded.push_back(static_cast<std::uint8_t>(byte));
        if (!utf8 && field + 1 != fields) encoded.push_back(0);
      }
      length(bytes, encoded.size());
      if (row == 0 && field == 19) invalid_at = bytes.size();
      bytes.insert(bytes.end(), encoded.begin(), encoded.end());
    }
    spans.push_back({UINT32_MAX - static_cast<std::uint32_t>(13 * row), begin,
                     static_cast<std::uint32_t>(bytes.size() - begin)});
  }
  rmm::cuda_stream stream;
  rmm::mr::cuda_memory_resource resource;
  rmm::device_buffer input(bytes.size(), ::cuda::stream_ref{stream}, resource);
  rmm::device_buffer records(spans.size() * sizeof(fg::RowSpan), ::cuda::stream_ref{stream}, resource);
  require_cuda(cudaMemcpyAsync(input.data(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice,
                              stream.value()), "wide model bytes");
  require_cuda(cudaMemcpyAsync(records.data(), spans.data(), records.size(), cudaMemcpyHostToDevice,
                              stream.value()), "wide model rows");
  fg::DeviceRecords view{static_cast<std::uint8_t const*>(input.data()), bytes.size(),
                        static_cast<fg::RowSpan const*>(records.data()), rows};
  auto decoded = fg::read_columns(schema, view, requests, ::cuda::stream_ref{stream}, resource);
  check(decoded.text_contains_nul == nul, "text NUL report excludes binary bytes");
  auto measured = [&](std::span<fg::FieldRequest const> selected) {
    readbacks = 0; waits = 0; observe = true;
    try {
      auto batch = fg::read_columns(schema, view, selected, ::cuda::stream_ref{stream}, resource);
      observe = false;
      return std::pair{readbacks.load(), waits.load()};
    } catch (...) { observe = false; throw; }
  };
  // Batched readback's phase waits and metadata downloads do not grow with field count.
  auto narrow = measured(std::span(requests).subspan(1, 1));
  auto wide = measured(requests);
  check(narrow.first != 0 && wide == narrow, "variable phase waits/readbacks are independent of projection width");
  auto ids = cugeo::geometry::cudf::test::download<std::int64_t>(decoded.columns[0]->view().head(), rows, stream.value());
  for (std::size_t row = 0; row < rows; ++row) check(ids[row] == spans[row].object_id, "sparse original ObjectIDs");
  for (std::size_t field = 0; field < fields; ++field) {
    auto const column = decoded.columns[field + 1]->view();
    auto mask = cugeo::geometry::cudf::test::download<::cudf::bitmask_type>(column.null_mask(), (rows + 31) / 32, stream.value());
    auto const offsets = column.child(0);
    std::vector<std::int64_t> starts;
    if (offsets.type().id() == ::cudf::type_id::INT64)
      starts = cugeo::geometry::cudf::test::download<std::int64_t>(offsets.head(), rows + 1, stream.value());
    else {
      auto narrow = cugeo::geometry::cudf::test::download<std::int32_t>(offsets.head(), rows + 1, stream.value());
      starts.assign(narrow.begin(), narrow.end());
    }
    auto values = cugeo::geometry::cudf::test::download(field + 1 == fields ? column.child(1).head() : column.head(),
                                               starts.back(), stream.value());
    std::size_t nulls{};
    for (std::size_t row = 0; row < rows; ++row) {
      auto const& want = expected[field][row];
      check(bool(mask[row / 32] & (1u << (row % 32))) == bool(want), "complete variable NULL mask");
      nulls += !want;
      if (!want) continue;
      std::string got(values.begin() + starts[row], values.begin() + starts[row + 1]);
      check(got == *want, "complete variable payload and empty bytes");
    }
    check(column.null_count() == static_cast<::cudf::size_type>(nulls), "complete null count");
  }
  auto empty = fg::read_columns(schema, {}, requests, ::cuda::stream_ref{stream}, resource);
  for (auto const& column : empty.columns) check(column->size() == 0, "empty wide batch");
  bytes[invalid_at] = utf8 ? 0xff : 0;
  if (!utf8) bytes[invalid_at + 1] = 0xdc;
  require_cuda(cudaMemcpyAsync(input.data(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice,
                              stream.value()), "invalid late field model");
  bool refused = false;
  try { (void)fg::read_columns(schema, view, requests, ::cuda::stream_ref{stream}, resource); }
  catch (StatusError const& error) { refused = error.status() == CUGEO_GEOMETRY_CUDF_IO_ERROR; }
  check(refused, "late variable Unicode failure is coded IO error");
}
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* destination, void const* source,
    std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
  if (observe && kind == cudaMemcpyDeviceToHost) ++readbacks;
  using Copy = cudaError_t(CUDARTAPI*)(void*, void const*, std::size_t, cudaMemcpyKind, cudaStream_t);
  return cugeo::geometry::cuda::test_support::next_symbol<Copy>("cudaMemcpyAsync")(
      destination, source, bytes, kind, stream);
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  if (observe) ++waits;
  return cugeo::geometry::cuda::test_support::next_symbol<decltype(&cudaStreamSynchronize)>("cudaStreamSynchronize")(stream);
}
int main(int argc, char** argv) {
  if (argc != 2 || std::string_view(argv[1]) != "--wide-model")
    return run_filegdb_column_test(argc, argv);
  try {
    for (bool utf8 : {false, true}) for (bool nul : {false, true}) wide_model(utf8, nul);
    std::cout << "PASS independent wide variable byte models\n";
    return 0;
  } catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
