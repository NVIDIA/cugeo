// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.h>
#include <stdio.h>
#include <string.h>

#define CHECK(call) do { if ((call) != CUGEO_RASTER_SUCCESS) { fprintf(stderr, "%s\n", error.message); return 1; } } while (0)

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  cugeo_raster_error error = {0};
  char description[] = "C band & a=b";
  char unit[] = "m/s";
  cugeo_raster_write_band_metadata_v1 band = {0};
  band.abi_size = sizeof(band);
  band.color_interpretation = CUGEO_RASTER_COLOR_GRAY;
  band.description = description;
  band.unit = unit;
  cugeo_raster_raster_write_profile_v1 profile = {0};
  profile.abi_size = sizeof(profile);
  profile.driver = CUGEO_RASTER_WRITE_DRIVER_GEOTIFF;
  profile.sample_type = CUGEO_RASTER_SAMPLE_UINT16;
  profile.width = 7; profile.height = 5; profile.band_count = 1;
  profile.band_metadata = &band;
  profile.compression = CUGEO_RASTER_COMPRESSION_NONE;
  profile.block_layout = CUGEO_RASTER_BLOCK_LAYOUT_STRIPS;
  profile.rows_per_strip = 5;
  cugeo_raster_writer_session_options options = {0};
  options.abi_size = sizeof(options);
  cugeo_raster_writer_session *writer = NULL;
  CHECK(cugeo_raster_writer_session_create(argv[1], &profile, NULL, 0, &options, &writer, &error));
  memset(description, 'x', sizeof(description)-1);
  memset(unit, 'x', sizeof(unit)-1);
  cugeo_raster_metadata *metadata = NULL;
  CHECK(cugeo_raster_writer_session_get_metadata(writer, &metadata, &error));
  char actual[128]; size_t required = 0; uint32_t status = 0;
  CHECK(cugeo_raster_metadata_get_band_text_v1(metadata, 0, 0, &status, actual, sizeof(actual), &required, &error));
  if (strcmp(actual, "C band & a=b") != 0 || status != CUGEO_RASTER_METADATA_PRESENT) return 3;
  cugeo_raster_metadata_release_v1(metadata);
  CHECK(cugeo_raster_writer_session_close(writer, &error));
  cugeo_raster_writer_session_release(writer);
  const cugeo_raster_writer_value driver = {4,0,0,0,"GTiff"};
  const cugeo_raster_writer_value width = {2,0,7,0,NULL}, height = {2,0,5,0,NULL}, count = {2,0,1,0,NULL};
  const cugeo_raster_writer_value dtype = {4,0,0,0,"uint16"};
  const cugeo_raster_writer_value desc = {4,0,0,0,"C band & a=b"}, units = {4,0,0,0,"m/s"};
  char text[] = "C dataset & a=b";
  const cugeo_raster_writer_value items[] = {{0,0,0,0,NULL},{4,0,0,0,"custom"},{4,0,0,0,"key"},{4,0,0,0,text}};
  const cugeo_raster_writer_option creation[] = {{"driver",&driver,1},{"width",&width,1},{"height",&height,1},{"count",&count,1},{"dtype",&dtype,1},{"descriptions",&desc,1},{"units",&units,1},{"metadata",items,4}};
  CHECK(cugeo_raster_writer_session_create(argv[1], NULL, creation, sizeof(creation)/sizeof(creation[0]), &options, &writer, &error));
  memset(text, 'x', sizeof(text)-1);
  CHECK(cugeo_raster_writer_session_get_metadata(writer, &metadata, &error));
  CHECK(cugeo_raster_writer_session_close(writer, &error));
  cugeo_raster_writer_session_release(writer);
  band.description = NULL; band.unit = NULL; profile.metadata = metadata;
  CHECK(cugeo_raster_writer_session_create(argv[1], &profile, NULL, 0, &options, &writer, &error));
  cugeo_raster_metadata_release_v1(metadata);
  CHECK(cugeo_raster_writer_session_close(writer, &error));
  cugeo_raster_writer_session_release(writer);
  return 0;
}
