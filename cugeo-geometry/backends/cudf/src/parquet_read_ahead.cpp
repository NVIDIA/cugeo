// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_read_ahead.hpp"

#include "block_device_facts.hpp"

#include <kvikio/defaults.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

// Linux's default read_ahead_kb, for files on no block device.
constexpr std::uint64_t kDefaultPieceBytes = 128 * 1024;

// POSIX_FADV_WILLNEED reads at most max(read_ahead_kb, max_sectors_kb) of
// each call (the kernel's force_page_cache_ra), so a larger extent is advised
// in pieces of that size.
std::uint64_t advice_piece_bytes(std::string const& path) {
  auto const facts = block_device_facts_of(path.c_str());
  if (!facts) return kDefaultPieceBytes;
  auto const kib = std::max(facts->readahead_kib, facts->max_request_kib);
  return kib == 0 ? kDefaultPieceBytes : static_cast<std::uint64_t>(kib) * 1024;
}

// `path` opened for advice, or -1 when it cannot be opened or is not a regular
// file. O_NONBLOCK keeps the open of a FIFO from waiting for a writer; it does
// not change how a regular file is read.
int open_regular(std::string const& path) {
  auto const descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY);
  if (descriptor < 0) return -1;
  struct stat status {};
  if (::fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode)) {
    ::close(descriptor);
    return -1;
  }
  return descriptor;
}

std::uint64_t chunk_begin(::cudf::io::parquet::ColumnChunkMetaData const& meta) {
  return meta.dictionary_page_offset > 0 &&
                 meta.dictionary_page_offset < meta.data_page_offset
             ? static_cast<std::uint64_t>(meta.dictionary_page_offset)
             : static_cast<std::uint64_t>(std::max<std::int64_t>(meta.data_page_offset, 0));
}

}

std::vector<FileExtent> column_chunk_extents(
    std::span<::cudf::io::parquet::FileMetaData const> footers,
    std::span<std::size_t const> files,
    std::span<std::vector<::cudf::size_type> const> row_groups,
    std::span<std::string const> columns) {
  std::vector<FileExtent> extents;
  append_column_chunk_extents(extents, footers, files, row_groups, columns);
  return extents;
}

void append_column_chunk_extents(std::vector<FileExtent>& extents,
                                 std::span<::cudf::io::parquet::FileMetaData const> footers,
                                 std::span<std::size_t const> files,
                                 std::span<std::vector<::cudf::size_type> const> row_groups,
                                 std::span<std::string const> columns) {
  for (std::size_t i = 0; i < files.size() && i < row_groups.size(); ++i) {
    if (files[i] >= footers.size()) continue;
    auto const& footer = footers[files[i]];
    for (auto const group : row_groups[i]) {
      if (group < 0 || static_cast<std::size_t>(group) >= footer.row_groups.size()) continue;
      for (auto const& chunk : footer.row_groups[group].columns) {
        auto const& meta = chunk.meta_data;
        if (meta.path_in_schema.empty() || meta.total_compressed_size <= 0 ||
            std::find(columns.begin(), columns.end(), meta.path_in_schema.front()) ==
                columns.end())
          continue;
        extents.push_back({files[i], chunk_begin(meta),
                           static_cast<std::uint64_t>(meta.total_compressed_size)});
      }
    }
  }
}

ParquetReadAhead::ParquetReadAhead(std::vector<std::string> paths)
    : paths_(std::move(paths)) {}

ParquetReadAhead::~ParquetReadAhead() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  if (thread_.joinable()) thread_.join();
}

bool ParquetReadAhead::advises() noexcept {
  try {
    return kvikio::defaults::is_compat_mode_preferred() &&
           !kvikio::defaults::auto_direct_io_read();
  } catch (...) {
    return false;
  }
}

void ParquetReadAhead::request(std::vector<FileExtent> extents) noexcept {
  if (extents.empty() || !advises()) return;
  try {
    std::lock_guard lock(mutex_);
    if (stop_) return;
    if (!thread_.joinable()) {
      piece_bytes_ = paths_.empty() ? kDefaultPieceBytes : advice_piece_bytes(paths_.front());
      thread_ = std::thread([this] { run(); });
    }
    for (auto const& extent : extents) accepted_bytes_ += extent.size;
    pending_ = std::move(extents);
    has_pending_ = true;
    ++accepted_;
  } catch (...) {
    return;
  }
  wake_.notify_one();
}

void ParquetReadAhead::wait_idle() {
  std::unique_lock lock(mutex_);
  idle_.wait(lock, [this] { return stop_ || (!has_pending_ && !busy_); });
}

std::uint64_t ParquetReadAhead::accepted() {
  std::lock_guard lock(mutex_);
  return accepted_;
}

std::uint64_t ParquetReadAhead::accepted_bytes() {
  std::lock_guard lock(mutex_);
  return accepted_bytes_;
}

void ParquetReadAhead::run() {
  std::unique_lock lock(mutex_);
  while (true) {
    wake_.wait(lock, [this] { return stop_ || has_pending_; });
    if (stop_) break;
    auto extents = std::move(pending_);
    has_pending_ = false;
    busy_ = true;
    lock.unlock();
    advise(extents);
    lock.lock();
    busy_ = false;
    if (!has_pending_) idle_.notify_all();
  }
  busy_ = false;
  idle_.notify_all();
}

void ParquetReadAhead::advise(std::vector<FileExtent> const& extents) {
  std::optional<std::size_t> open_file;
  int descriptor = -1;
  auto const close_open = [&] {
    if (descriptor >= 0) ::close(descriptor);
    descriptor = -1;
  };
  for (auto const& extent : extents) {
    if (extent.file >= paths_.size()) continue;
    if (open_file != extent.file) {
      close_open();
      open_file = extent.file;
      descriptor = open_regular(paths_[extent.file]);
    }
    if (descriptor < 0) continue;
    for (std::uint64_t done = 0; done < extent.size;) {
      if (stop_.load(std::memory_order_relaxed)) {
        close_open();
        return;
      }
      auto const piece = std::min(piece_bytes_, extent.size - done);
      ::posix_fadvise(descriptor, static_cast<off_t>(extent.offset + done),
                      static_cast<off_t>(piece), POSIX_FADV_WILLNEED);
      done += piece;
    }
  }
  close_open();
}

}
