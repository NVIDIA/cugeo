// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/read.hpp>
#include <string>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  std::string description = "C++ band & a=b", unit = "m/s";
  cugeo::raster::write_band_metadata band{};
  band.abi_size = sizeof(band);
  band.color_interpretation = CUGEO_RASTER_COLOR_GRAY;
  band.description = description.c_str(); band.unit = unit.c_str();
  cugeo::raster::raster_write_profile profile{};
  profile.abi_size = sizeof(profile);
  profile.driver = CUGEO_RASTER_WRITE_DRIVER_GEOTIFF;
  profile.sample_type = CUGEO_RASTER_SAMPLE_UINT16;
  profile.width = 7; profile.height = 5; profile.band_count = 1;
  profile.band_metadata = &band;
  profile.compression = CUGEO_RASTER_COMPRESSION_NONE;
  profile.block_layout = CUGEO_RASTER_BLOCK_LAYOUT_STRIPS;
  profile.rows_per_strip = 5;
  auto writer = cugeo::raster::raster_writer::create(argv[1], profile);
  description.assign(description.size(), 'x'); unit.assign(unit.size(), 'x');
  auto metadata = writer.metadata();
  if (metadata.descriptions.at(0).value != "C++ band & a=b" || metadata.units.at(0).value != "m/s") return 3;
  writer.close();
  return writer.receipt().has_value() ? 0 : 4;
}
