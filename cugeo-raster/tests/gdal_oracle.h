// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_RASTER_TEST_GDAL_ORACLE_H
#define CUGEO_RASTER_TEST_GDAL_ORACLE_H

#include <gdal.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cugeo_raster_test {

[[noreturn]] inline void gdal_oracle_fail(const char *operation) {
  std::fprintf(stderr, "GDAL oracle failed: %s\n", operation);
  std::exit(1);
}

class GdalU16Oracle {
 public:
  explicit GdalU16Oracle(const char *path) {
    static const bool registered = [] {
      GDALAllRegister();
      return true;
    }();
    (void)registered;
    const char *allowed_drivers[] = {"GTiff", nullptr};
    dataset_ = GDALOpenEx(path, GDAL_OF_RASTER | GDAL_OF_READONLY,
                          allowed_drivers, nullptr, nullptr);
    if (dataset_ == nullptr) gdal_oracle_fail("open GTiff");
  }

  ~GdalU16Oracle() { GDALClose(dataset_); }

  GdalU16Oracle(const GdalU16Oracle &) = delete;
  GdalU16Oracle &operator=(const GdalU16Oracle &) = delete;

  std::vector<uint16_t> read(size_t x, size_t y, size_t width, size_t height,
                             size_t bands) const {
    if (GDALGetRasterCount(dataset_) != static_cast<int>(bands) ||
        x + width > static_cast<size_t>(GDALGetRasterXSize(dataset_)) ||
        y + height > static_cast<size_t>(GDALGetRasterYSize(dataset_))) {
      gdal_oracle_fail("validate window and band count");
    }
    std::vector<uint16_t> pixels(width * height * bands);
    const CPLErr status = GDALDatasetRasterIO(
        dataset_, GF_Read, static_cast<int>(x), static_cast<int>(y),
        static_cast<int>(width), static_cast<int>(height), pixels.data(),
        static_cast<int>(width), static_cast<int>(height), GDT_UInt16,
        static_cast<int>(bands), nullptr,
        static_cast<GSpacing>(bands * sizeof(uint16_t)),
        static_cast<GSpacing>(width * bands * sizeof(uint16_t)),
        static_cast<GSpacing>(sizeof(uint16_t)));
    if (status != CE_None) gdal_oracle_fail("read UInt16 window");
    return pixels;
  }

 private:
  GDALDatasetH dataset_ = nullptr;
};

inline std::vector<uint16_t> gdal_read_u16(const char *path, size_t x,
                                           size_t y, size_t width,
                                           size_t height, size_t bands) {
  GdalU16Oracle oracle(path);
  return oracle.read(x, y, width, height, bands);
}

}  // namespace cugeo_raster_test

#endif
