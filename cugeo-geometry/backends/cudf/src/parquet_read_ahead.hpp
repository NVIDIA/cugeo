// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Read-ahead warms only the page cache: GDS and O_DIRECT bypass it. Nonblocking
// opens avoid hanging on paths replaced by FIFOs or devices.

#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Bytes [offset, offset + size) of dataset file `file`.
struct FileExtent final {
  std::size_t file{};
  std::uint64_t offset{};
  std::uint64_t size{};

  friend bool operator==(FileExtent const&, FileExtent const&) = default;
};

// The column chunks a projected read of `columns` (top-level column names;
// every leaf chunk under each) fetches from row groups `row_groups[i]` of
// file `files[i]`, as file extents in file, row group and column order. A
// chunk begins at its dictionary page when it has one before its first data
// page, and spans its total compressed size. Row-group indices outside a
// footer, and chunks without a positive size, contribute nothing.
[[nodiscard]] std::vector<FileExtent> column_chunk_extents(
    std::span<::cudf::io::parquet::FileMetaData const> footers,
    std::span<std::size_t const> files,
    std::span<std::vector<::cudf::size_type> const> row_groups,
    std::span<std::string const> columns);
// column_chunk_extents appended to `extents`.
void append_column_chunk_extents(std::vector<FileExtent>& extents,
                                 std::span<::cudf::io::parquet::FileMetaData const> footers,
                                 std::span<std::size_t const> files,
                                 std::span<std::vector<::cudf::size_type> const> row_groups,
                                 std::span<std::string const> columns);

class ParquetReadAhead final {
 public:
  // `paths`: the dataset's files, indexed as FileExtent::file.
  explicit ParquetReadAhead(std::vector<std::string> paths);
  ~ParquetReadAhead();
  ParquetReadAhead(ParquetReadAhead const&) = delete;
  ParquetReadAhead& operator=(ParquetReadAhead const&) = delete;

  // Whether request() advises under KvikIO's current read mode: false while
  // KvikIO prefers GPUDirect Storage or reads with O_DIRECT
  // (kvikio::defaults::auto_direct_io_read), or when the mode cannot be read.
  // Callers check it before describing a read-ahead.
  [[nodiscard]] static bool advises() noexcept;

  // Replaces the pending read-ahead with `extents` and returns at once.
  // Does nothing unless advises(). Never throws: a
  // read-ahead that cannot start, or a file that cannot be opened or is not
  // a regular file, is skipped.
  void request(std::vector<FileExtent> extents) noexcept;

  // Blocks until no request is pending and the thread is idle, having issued
  // the advice for the last request it took. A request that a later one
  // replaced before the thread took it is never advised. The kernel reads
  // advised pages asynchronously, so some may still be arriving when this
  // returns.
  void wait_idle();

  // Requests accepted so far, and the bytes of their extents.
  [[nodiscard]] std::uint64_t accepted();
  [[nodiscard]] std::uint64_t accepted_bytes();

 private:
  void run();
  void advise(std::vector<FileExtent> const& extents);

  std::vector<std::string> paths_;
  std::uint64_t piece_bytes_{};
  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable idle_;
  std::vector<FileExtent> pending_;
  std::uint64_t accepted_{};
  std::uint64_t accepted_bytes_{};
  bool has_pending_{};
  bool busy_{};
  // Written under mutex_; read without it between advice pieces.
  std::atomic<bool> stop_{};
  std::thread thread_;
};

}
