// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Vertical offset grids and resource directories for the native harnesses
// that resolve grid routes.
#pragma once

#include "cuda_harness.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>

namespace cugeo_proj_test {

// A pixel-is-point vertical offset GeoTIFF with GDAL metadata and nodata.
struct Grid {
  double west, north, step;
  uint32_t columns, rows;
};

inline void put16(std::vector<uint8_t> &out, uint16_t value) {
  out.push_back(value & 0xff);
  out.push_back(value >> 8);
}

inline void put32(std::vector<uint8_t> &out, uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) out.push_back((value >> shift) & 0xff);
}

// Writes `grid`'s directory with `samples` as its one strip, stored with
// TIFF `compression`.
inline void write_grid_file(const std::string &path, const Grid &grid,
                            const std::vector<float> &samples,
                            uint16_t compression) {
  std::vector<uint8_t> extra;
  auto place = [&](const void *bytes, size_t size) {
    const size_t offset = extra.size();
    const auto *data = static_cast<const uint8_t *>(bytes);
    extra.insert(extra.end(), data, data + size);
    if (extra.size() % 2) extra.push_back(0);
    return offset;
  };
  const double scale[3] = {grid.step, grid.step, 0.0};
  const double tie[6] = {0.0, 0.0, 0.0, grid.west, grid.north, 0.0};
  const uint16_t keys[20] = {1,    1, 0, 4,    1024, 0, 1, 2,    1025, 0,
                             1,    2, 2048, 0, 1, 4326, 2054, 0, 1, 9102};
  const std::string metadata =
      "<GDALMetadata><Item name=\"TYPE\">VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL"
      "</Item></GDALMetadata>";
  const std::string nodata = "-32768";
  const size_t scale_at = place(scale, sizeof(scale));
  const size_t tie_at = place(tie, sizeof(tie));
  const size_t keys_at = place(keys, sizeof(keys));
  const size_t nodata_at = place(nodata.c_str(), nodata.size() + 1);
  const size_t metadata_at = place(metadata.c_str(), metadata.size() + 1);
  const size_t samples_at = place(samples.data(), samples.size() * 4);
  const uint16_t entries = 16;
  const uint32_t base = 8 + 2 + 12 * entries + 4;
  struct Entry {
    uint16_t tag, type;
    uint32_t count, value;
  };
  const Entry table[entries] = {
      {256, 4, 1, grid.columns},
      {257, 4, 1, grid.rows},
      {258, 3, 1, 32},
      {259, 3, 1, compression},
      {262, 3, 1, 1},
      {273, 4, 1, uint32_t(base + samples_at)},
      {277, 3, 1, 1},
      {278, 4, 1, grid.rows},
      {279, 4, 1, uint32_t(samples.size() * 4)},
      {284, 3, 1, 1},
      {339, 3, 1, 3},
      {33550, 12, 3, uint32_t(base + scale_at)},
      {33922, 12, 6, uint32_t(base + tie_at)},
      {34735, 3, 20, uint32_t(base + keys_at)},
      {42112, 2, uint32_t(metadata.size() + 1), uint32_t(base + metadata_at)},
      {42113, 2, uint32_t(nodata.size() + 1), uint32_t(base + nodata_at)},
  };
  std::vector<uint8_t> file = {'I', 'I', 42, 0};
  put32(file, 8);
  put16(file, entries);
  for (const Entry &entry : table) {
    put16(file, entry.tag);
    put16(file, entry.type);
    put32(file, entry.count);
    put32(file, entry.value);
  }
  put32(file, 0);
  file.insert(file.end(), extra.begin(), extra.end());
  FILE *handle = std::fopen(path.c_str(), "wb");
  if (handle == nullptr ||
      std::fwrite(file.data(), 1, file.size(), handle) != file.size() ||
      std::fclose(handle) != 0)
    fail("write grid", path.c_str());
}

// Samples `value(longitude, latitude)` at each node; -32768 is nodata.
inline void write_grid(const std::string &path, const Grid &grid,
                       const std::function<float(double, double)> &value) {
  std::vector<float> samples;
  for (uint32_t row = 0; row < grid.rows; ++row)
    for (uint32_t column = 0; column < grid.columns; ++column)
      samples.push_back(value(grid.west + column * grid.step,
                              grid.north - row * grid.step));
  write_grid_file(path, grid, samples, 1);
}

// A deflate grid whose one strip holds four samples: its decoded footprint
// is declared by `grid`, not stored.
inline void write_declared_grid(const std::string &path, const Grid &grid) {
  write_grid_file(path, grid, std::vector<float>(4, 0.0f), 8);
}

// An empty directory /tmp/cugeo-proj-<label>-<pid>.
inline std::string temporary_directory(const char *label) {
  const std::string path = "/tmp/cugeo-proj-" + std::string(label) + "-" +
                           std::to_string(getpid());
  const std::string command = "rm -rf '" + path + "' && mkdir -p '" + path + "'";
  if (std::system(command.c_str()) != 0) fail("create", path.c_str());
  return path;
}

inline void remove_directory(const std::string &path) {
  const std::string command = "rm -rf '" + path + "'";
  if (std::system(command.c_str()) != 0) fail("remove", path.c_str());
}

}  // namespace cugeo_proj_test
