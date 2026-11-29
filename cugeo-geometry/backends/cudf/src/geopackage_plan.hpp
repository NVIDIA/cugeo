// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>

namespace cugeo::geometry::cudf::gpkg {
enum class Fault { invalid = 2, unsupported = 3, changed = 4 };
struct Error : std::runtime_error {
  Fault code;
  Error(Fault c, std::string const& message) : std::runtime_error(message), code(c) {}
};
struct Piece { std::uint64_t source, destination, bytes; };
struct Row { std::uint64_t offset, bytes; std::int64_t id; };
struct Plan {
  std::vector<Piece> pieces;
  std::vector<Row> rows;
  std::vector<std::uint32_t> pages;
  std::vector<std::string> names;
  std::vector<unsigned> types;
  std::string crs;
  std::int32_t srid{}, authority_srid{};
  bool crs_defined{};
  std::uint32_t families{}, axes{1};
  std::int32_t geometry{-1}, primary_key{-1};
  std::uint64_t payload_bytes{}, planning_bytes{}, overflow_pages{};
  std::uint32_t page_size{};
};
// Plans ordinary UTF-8 rowid feature tables in caller-quiescent, clean files.
// Checks identity, size, mtime/ctime and sidecars; these detect changes but do
// not establish a snapshot against a concurrent writer. Owns its descriptor.
class File {
 public:
  explicit File(std::string path);
  ~File();
  File(File const&) = delete;
  File& operator=(File const&) = delete;
  Plan plan(std::string const& layer);
  void unchanged() const;
  int descriptor() const { return fd_; }
 private:
  std::vector<std::uint8_t> read(std::uint64_t offset, std::uint64_t count);
  std::vector<Row> table(std::uint32_t root, std::vector<Piece>& pieces);
  std::vector<std::vector<std::string>> metadata(std::uint32_t root, int rowid_column = -1);
  std::string path_;
  int fd_{-1};
  struct stat identity_{};
  std::uint32_t page_size_{}, usable_{}, page_count_{};
  std::uint64_t planning_bytes_{};
};
}
