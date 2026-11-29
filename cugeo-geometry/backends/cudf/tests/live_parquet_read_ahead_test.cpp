// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Read-ahead of a Parquet source's next read (parquet_read_ahead.hpp).
//
// column_chunk_extents: the projected chunks of the selected row groups, from
// the dictionary page when one precedes the data, every leaf of a nested
// column, nothing for an unselected column, a row group outside the footer or
// an empty chunk.
//
// In DIRECTORY, writes an uncompressed four-row-group file whose two INT64
// columns do not compress, evicts it from the page cache, and reads row group
// 0 as a row range: the source reads ahead that range and the next, so row
// group 1's projected chunks are resident afterwards while row group 2's,
// beyond one read of look-ahead, are not. Advised pages arrive
// asynchronously, so the check waits up to 30 s for row group 1. A complete
// read the device holds whole asks once for every row group, as does a
// complete read of a one-row-group file. A complete read in batches asks, per
// batch, for that batch and a next one of as many row groups: through an
// application device allocator, whose batches hold row groups up to an eighth
// of the read, each of the four equal row groups is a batch, so the read asks
// four times for seven row groups' extents. Where the file's pages cannot be
// evicted, as on tmpfs, the residency checks print SKIP and the test exits 77
// after the other checks have passed. DIRECTORY's files are removed at exit,
// also when a check fails.

#include "cugeo/geometry/cudf/api.h"
#include "parquet_source_internal.hpp"
#include "support/native_test_context.hpp"

#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using cugeo::geometry::cudf::detail::column_chunk_extents;
using cugeo::geometry::cudf::detail::FileExtent;

constexpr ::cudf::size_type kGroupRows = 1 << 20;
constexpr int kGroups = 4;

fs::path test_directory;

void expect(bool condition, std::string const& message) {
  if (condition) return;
  std::fprintf(stderr, "live_parquet_read_ahead_test: %s\n", message.c_str());
  std::error_code ignored;
  if (!test_directory.empty()) fs::remove_all(test_directory, ignored);
  std::exit(1);
}

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

::cudf::io::parquet::ColumnChunk chunk(std::vector<std::string> path, std::int64_t dictionary,
                                     std::int64_t data, std::int64_t size) {
  ::cudf::io::parquet::ColumnChunk value;
  value.meta_data.path_in_schema = std::move(path);
  value.meta_data.dictionary_page_offset = dictionary;
  value.meta_data.data_page_offset = data;
  value.meta_data.total_compressed_size = size;
  return value;
}

void check_extents() {
  std::vector<::cudf::io::parquet::FileMetaData> footers(2);
  footers[0].row_groups.resize(2);
  footers[0].row_groups[0].columns = {chunk({"a"}, 0, 4, 100), chunk({"b"}, 104, 150, 200),
                                      chunk({"geometry", "x"}, 0, 304, 50),
                                      chunk({"geometry", "y"}, 0, 354, 50)};
  footers[0].row_groups[1].columns = {chunk({"a"}, 0, 404, 100), chunk({"b"}, 0, 504, 0),
                                      chunk({"geometry", "x"}, 0, 504, 60),
                                      chunk({"geometry", "y"}, 0, 564, 60)};
  footers[1].row_groups.resize(1);
  footers[1].row_groups[0].columns = {chunk({"a"}, 900, 800, 30), chunk({"b"}, 0, 830, 40)};
  std::vector<std::string> const columns{"b", "geometry"};
  std::vector<std::size_t> const files{0, 1};
  std::vector<std::vector<::cudf::size_type>> const groups{{0, 1, 7}, {0}};
  auto const extents = column_chunk_extents(footers, files, groups, columns);
  std::vector<FileExtent> const expected{{0, 104, 200}, {0, 304, 50}, {0, 354, 50},
                                         {0, 504, 60},  {0, 564, 60}, {1, 830, 40}};
  expect(extents == expected, "column chunk extents");
  std::vector<std::string> const first{"a"};
  auto const after_data =
      column_chunk_extents(footers, std::vector<std::size_t>{1},
                           std::vector<std::vector<::cudf::size_type>>{{0}}, first);
  expect(after_data == std::vector<FileExtent>{{1, 800, 30}},
         "a dictionary offset after the first data page is not the chunk's start");
}

std::uint64_t mix(std::uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

void write_file(fs::path const& path, int groups) {
  auto const rows = static_cast<std::size_t>(kGroupRows) * groups;
  std::vector<std::int64_t> keys(rows), values(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    keys[row] = static_cast<std::int64_t>(mix(row));
    values[row] = static_cast<std::int64_t>(mix(row + rows));
  }
  auto stream = ::cudf::get_default_stream();
  std::vector<std::unique_ptr<::cudf::column>> columns;
  for (auto* host : {&keys, &values}) {
    rmm::device_buffer buffer{host->data(), host->size() * sizeof(std::int64_t), stream};
    columns.push_back(std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::INT64},
                                                     static_cast<::cudf::size_type>(rows),
                                                     std::move(buffer), rmm::device_buffer{}, 0));
  }
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("value").set_nullability(false);
  auto options =
      ::cudf::io::chunked_parquet_writer_options::builder(::cudf::io::sink_info{path.string()})
          .metadata(std::move(metadata))
          .compression(::cudf::io::compression_type::NONE)
          .dictionary_policy(::cudf::io::dictionary_policy::NEVER)
          .row_group_size_rows(kGroupRows)
          .build();
  ::cudf::io::chunked_parquet_writer writer{options};
  for (int group = 0; group < groups; ++group) {
    auto const slice = ::cudf::slice(table.view(), {group * kGroupRows, (group + 1) * kGroupRows});
    writer.write(slice.front());
  }
  writer.close();
}

// Fraction of the pages of `extents` in the page cache.
double resident(int descriptor, std::vector<FileExtent> const& extents) {
  auto const page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
  std::uint64_t pages{}, present{};
  for (auto const& extent : extents) {
    auto const begin = extent.offset / page * page;
    auto const length = extent.offset + extent.size - begin;
    void* map = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, descriptor,
                       static_cast<off_t>(begin));
    expect(map != MAP_FAILED, "mmap");
    std::vector<unsigned char> vector((length + page - 1) / page);
    expect(::mincore(map, length, vector.data()) == 0, "mincore");
    ::munmap(map, length);
    for (auto const entry : vector) present += entry & 1;
    pages += vector.size();
  }
  return pages == 0 ? 0.0 : static_cast<double>(present) / static_cast<double>(pages);
}

// The resident share of `extents` once it reaches `share`, or after 30 s.
double wait_resident(int descriptor, std::vector<FileExtent> const& extents, double share) {
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  auto value = resident(descriptor, extents);
  while (value < share && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    value = resident(descriptor, extents);
  }
  return value;
}

void evict(int descriptor) {
  expect(::fdatasync(descriptor) == 0, "fdatasync");
  expect(::posix_fadvise(descriptor, 0, 0, POSIX_FADV_DONTNEED) == 0, "evict");
}

// An application device allocator over cudaMallocAsync.
struct Device final {
  static cugeo_geometry_cudf_status allocate(void*, std::uint64_t bytes, std::uint64_t, std::uintptr_t stream,
                               void** out) {
    return cudaMallocAsync(out, bytes == 0 ? 1 : bytes,
                           reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
               ? CUGEO_GEOMETRY_CUDF_SUCCESS
               : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
  static void deallocate(void*, void* pointer, std::uint64_t, std::uint64_t,
                         std::uintptr_t stream) {
    expect(cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
           "device block free");
  }
  static void release(void*) {}

  static cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    return value;
  }
};

std::vector<cugeo_geometry_cudf_bytes> const kColumns{bytes("key"), bytes("value")};

cugeo_geometry_cudf_parquet_projection projection() {
  auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  value.column_count = kColumns.size();
  value.columns = kColumns.data();
  value.input_id = bytes("read-ahead");
  value.row_domain_name = bytes("read-ahead-rows");
  return value;
}

cugeo_geometry_cudf_parquet_source* open_source(cugeo_geometry_cudf_context* context, std::string const& path) {
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(path);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_parquet_source* source{};
  auto const status = cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source, &diagnostic);
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
         "open: status " + std::to_string(status) + ": " + diagnostic.message);
  return source;
}

std::vector<FileExtent> group_extents(cugeo_geometry_cudf_parquet_source const& source, ::cudf::size_type group) {
  std::vector<std::string> const columns{"key", "value"};
  return column_chunk_extents(source.dataset().footers, std::vector<std::size_t>{0},
                              std::vector<std::vector<::cudf::size_type>>{{group}}, columns);
}

std::uint64_t bytes_of(std::vector<FileExtent> const& extents) {
  std::uint64_t total{};
  for (auto const& extent : extents) total += extent.size;
  return total;
}

cugeo_geometry_cudf_table* read_complete(cugeo_geometry_cudf_parquet_source* source) {
  auto const view = projection();
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_table* table{};
  auto const status = cugeo_geometry_cudf_parquet_source_read(source, &view, &table, &diagnostic);
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
         "complete read: status " + std::to_string(status) + ": " + diagnostic.message);
  return table;
}

}

int main(int argc, char** argv) {
  expect(argc == 2, "usage: live_parquet_read_ahead_test DIRECTORY");
  check_extents();

  auto const directory = fs::path{argv[1]} / ("read-ahead." + std::to_string(::getpid()));
  test_directory = directory;
  fs::remove_all(directory);
  fs::create_directories(directory);
  auto const path = (directory / "part.parquet").string();
  auto const single = (directory / "single.parquet").string();
  int status = 0;
  {
    cugeo::geometry::cudf::test::NativeContext context;
    write_file(path, kGroups);
    write_file(single, 1);
    auto const descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    expect(descriptor >= 0, "open " + path);
    auto* source = open_source(context.value, path);
    expect(source->dataset().footers.size() == 1 &&
               source->dataset().footers[0].row_groups.size() == kGroups,
           "the written file has four row groups");
    auto& read_ahead = *source->dataset().read_ahead;
    auto const current = group_extents(*source, 0);
    auto const next = group_extents(*source, 1);
    auto const beyond = group_extents(*source, 2);
    evict(descriptor);
    auto const evictable = resident(descriptor, next) <= 0.1 && resident(descriptor, beyond) <= 0.1;
    {
      auto const view = projection();
      auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      range.first_row = 0;
      range.row_count = kGroupRows;
      auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
      auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
      cugeo_geometry_cudf_table* table{};
      auto const read =
          cugeo_geometry_cudf_parquet_source_read_rows(source, &view, &range, &table, &info, &diagnostic);
      expect(read == CUGEO_GEOMETRY_CUDF_SUCCESS,
             "range read: status " + std::to_string(read) + ": " + diagnostic.message);
      cugeo_geometry_cudf_table_release(table);
      read_ahead.wait_idle();
      expect(read_ahead.accepted() == 1, "a range read requests one read-ahead");
      expect(read_ahead.accepted_bytes() == bytes_of(current) + bytes_of(next),
             "a range read asks for its own row group and the next");
      if (evictable) {
        auto const next_share = wait_resident(descriptor, next, 0.9);
        auto const beyond_share = resident(descriptor, beyond);
        std::printf("after reading row group 0: row group 1 %.3f resident, row group 2 %.3f\n",
                    next_share, beyond_share);
        expect(next_share >= 0.9, "row group 1 was not read ahead");
        expect(beyond_share <= 0.1, "row group 2 was read ahead beyond one read");
      } else {
        std::printf("SKIP %s cannot be evicted from the page cache; residency unchecked\n",
                    path.c_str());
        status = 77;
      }

      evict(descriptor);
      auto const before = read_ahead.accepted();
      auto const before_bytes = read_ahead.accepted_bytes();
      cugeo_geometry_cudf_table_release(read_complete(source));
      read_ahead.wait_idle();
      expect(read_ahead.accepted() - before == 1 &&
                 read_ahead.accepted_bytes() - before_bytes == kGroups * bytes_of(next),
             "a complete read the device holds whole asks once for every row group");

      auto* one = open_source(context.value, single);
      auto& one_ahead = *one->dataset().read_ahead;
      cugeo_geometry_cudf_table_release(read_complete(one));
      one_ahead.wait_idle();
      expect(one->dataset().footers[0].row_groups.size() == 1 && one_ahead.accepted() == 1 &&
                 one_ahead.accepted_bytes() == bytes_of(next),
             "a one-batch complete read asks for its batch");
      cugeo_geometry_cudf_parquet_source_release(one);
    }
    cugeo_geometry_cudf_parquet_source_release(source);
    ::close(descriptor);
  }
  {
    auto const allocator = Device::callbacks();
    cugeo::geometry::cudf::test::NativeContext context{{.device_allocator = &allocator}};
    auto* source = open_source(context.value, path);
    auto& read_ahead = *source->dataset().read_ahead;
    auto const extents = bytes_of(group_extents(*source, 0));
    cugeo_geometry_cudf_table_release(read_complete(source));
    read_ahead.wait_idle();
    std::printf("batched complete read requested %llu read-aheads\n",
                static_cast<unsigned long long>(read_ahead.accepted()));
    expect(read_ahead.accepted() == kGroups && read_ahead.accepted_bytes() == 7 * extents,
           "each batch of a complete read asks for itself and a next batch of as many "
           "row groups");
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  fs::remove_all(directory);
  return status;
}
