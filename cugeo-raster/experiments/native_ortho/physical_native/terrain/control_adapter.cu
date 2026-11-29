// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
 * On-demand native terrain fixture comparison; excluded from normal builds.
 */
#include "adapter.cu"
#include <fstream>
namespace {
std::vector<double> download_control(const double *source, size_t count,
                                     CUstream stream) {
  void *host = nullptr;
  driver(cuMemHostAlloc(&host, bytes(count, 8), 0));
  try {
    driver(cuMemcpyDtoHAsync(host, reinterpret_cast<CUdeviceptr>(source),
                             bytes(count, 8), stream));
    driver(cuStreamSynchronize(stream));
    std::vector<double> values(static_cast<double *>(host),
                               static_cast<double *>(host) + count);
    driver(cuMemFreeHost(host));
    return values;
  } catch (...) {
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS)
      std::abort();
    cuMemFreeHost(host);
    throw;
  }
}
void compare_control(const std::string &path,
                     const std::vector<double> &actual) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(file.good(), "missing independent terrain fixture");
  require(file.tellg() == std::streampos(bytes(actual.size(), 8)),
          "independent terrain fixture extent differs");
  std::vector<double> expected(actual.size());
  file.seekg(0);
  file.read(reinterpret_cast<char *>(expected.data()),
            bytes(expected.size(), 8));
  require(file.good() && !expected.empty(),
          "incomplete independent terrain fixture");
  for (size_t i = 0; i < actual.size(); ++i)
    if (std::memcmp(&actual[i], &expected[i], 8) != 0)
      throw Failure{1, path + " differs at " + std::to_string(i) +
                           ": native=" + std::to_string(actual[i]) +
                           " control=" + std::to_string(expected[i])};
}
} // namespace
extern "C" int cugeo_terrain_control_compare(void *handle, const char *folder,
                                             char *error, size_t size) {
  return boundary(error, size, [&] {
    require(handle && folder, "null terrain control input");
    auto atlas = static_cast<AtlasHandle *>(handle)->atlas;
    ContextScope current(atlas->storage.context);
    atlas->storage.wait();
    auto metadata = download_control(atlas->metadata, atlas->tile_count * 64,
                                     atlas->storage.stream);
    if (!atlas->trees) {
      require(atlas->parts.size() == size_t(atlas->tile_count), "incomplete leased terrain atlas");
      std::vector<double> heights, trees;
      for (size_t i = 0; i < atlas->parts.size(); ++i) {
        auto tile = atlas->parts[i];
        double *m = metadata.data() + i * 64;
        // Packed offsets describe the independent control's contiguous transport.
        m[8] = heights.size();
        m[9] = trees.size();
        auto h = download_control(tile->heights, size_t(m[0] * m[1]), atlas->storage.stream);
        auto t = download_control(tile->trees, tree_plan(m[0]).size, atlas->storage.stream);
        heights.insert(heights.end(), h.begin(), h.end());
        trees.insert(trees.end(), t.begin(), t.end());
      }
      std::string root(folder);
      compare_control(root + "/metadata.bin", metadata);
      compare_control(root + "/heights.bin", heights);
      compare_control(root + "/trees.bin", trees);
      return;
    }
    size_t height_count = 0, tree_count = 0;
    for (int t = 0; t < atlas->tile_count; ++t) {
      const double *m = metadata.data() + t * 64;
      height_count = std::max(height_count, size_t(m[8] + m[0] * m[1]));
      tree_count = std::max(tree_count, size_t(m[9]) + tree_plan(m[0]).size);
    }
    std::string root(folder);
    compare_control(root + "/metadata.bin", metadata);
    compare_control(
        root + "/heights.bin",
        download_control(atlas->heights, height_count, atlas->storage.stream));
    compare_control(
        root + "/trees.bin",
        download_control(atlas->trees, tree_count, atlas->storage.stream));
  });
}
