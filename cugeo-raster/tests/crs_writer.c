// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Merge-tier native ownership, admission and raw GeoKeys against runtime PROJ. */
#include <cugeo/raster/raster.h>
#include <proj.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __cplusplus
#include <cugeo/raster/read.hpp>
#include <cugeo/raster/dataset.hpp>
#define CAST(type, value) static_cast<type>(value)
#else
#define CAST(type, value) ((type)(value))
#endif

static uint32_t little(const unsigned char *bytes, size_t count) {
  uint32_t value = 0;
  for (size_t index = 0; index < count; ++index) value |= CAST(uint32_t, bytes[index]) << (8 * index);
  return value;
}

static void check_keys(const char *path, uint32_t model, uint32_t epsg) {
  FILE *file = fopen(path, "rb");
  assert(file);
  unsigned char header[8];
  assert(fread(header, 1, sizeof(header), file) == sizeof(header));
  assert(header[0] == 'I' && header[1] == 'I' && little(header + 2, 2) == 42);
  assert(fseek(file, CAST(long, little(header + 4, 4)), SEEK_SET) == 0);
  unsigned char count[2];
  assert(fread(count, 1, 2, file) == 2);
  int compared = 0;
  for (size_t index = 0; index < little(count, 2); ++index) {
    unsigned char entry[12];
    assert(fread(entry, 1, 12, file) == 12);
    if (little(entry, 2) != 34735) continue;
    assert(little(entry + 2, 2) == 3);
    const size_t size = little(entry + 4, 4);
    assert(size >= 4 && size <= 1024);
    unsigned char *keys = CAST(unsigned char *, malloc(size * 2));
    assert(keys);
    assert(fseek(file, CAST(long, little(entry + 8, 4)), SEEK_SET) == 0);
    assert(fread(keys, 2, size, file) == size);
    for (size_t key = 4; key + 3 < size; key += 4) {
      const uint32_t id = little(keys + key * 2, 2);
      const uint32_t value = little(keys + key * 2 + 6, 2);
      if (id == 1024) { assert(value == model); ++compared; }
      if (id == 2048 || id == 3072) {
        assert(id == (model == 2 ? 2048u : 3072u));
        assert(value == epsg);
        ++compared;
      }
    }
    free(keys);
    break;
  }
  assert(compared == 2);
  assert(fclose(file) == 0);
}

static char *stored_ascii(const char *path) {
  FILE *file = fopen(path, "rb");
  assert(file);
  unsigned char header[8], count[2];
  assert(fread(header, 1, 8, file) == 8);
  assert(header[0] == 'I' && header[1] == 'I' && little(header + 2, 2) == 42);
  assert(fseek(file, CAST(long, little(header + 4, 4)), SEEK_SET) == 0);
  assert(fread(count, 1, 2, file) == 2);
  char *result = NULL;
  for (size_t index = 0; index < little(count, 2); ++index) {
    unsigned char entry[12];
    assert(fread(entry, 1, 12, file) == 12);
    if (little(entry, 2) != 34737) continue;
    assert(little(entry + 2, 2) == 2);
    const size_t size = little(entry + 4, 4);
    assert(size > 4 && size < 65536);
    result = CAST(char *, calloc(size + 1, 1));
    assert(result);
    assert(fseek(file, CAST(long, little(entry + 8, 4)), SEEK_SET) == 0);
    assert(fread(result, 1, size, file) == size);
    break;
  }
  assert(fclose(file) == 0);
  return result;
}

static void check_metadata(const char *path, uint32_t epsg, PJ_CONTEXT *context) {
  cugeo_raster_error error = {sizeof(cugeo_raster_error), 0, {0}};
  cugeo_raster_dataset *dataset = NULL;
  assert(cugeo_raster_dataset_open_v1(path, &dataset, &error) == 0);
  cugeo_raster_georeference_v1 record;
  memset(&record, 0, sizeof(record));
  record.abi_size = sizeof(record);
  assert(cugeo_raster_dataset_get_georeference_v1(dataset, &record, &error) == 0);
  char *expected_raw = stored_ascii(path);
  assert(record.crs_text_bytes == (expected_raw ? strlen(expected_raw) + 1 : 0));
  size_t required = 999;
  char *raw = CAST(char *, calloc(CAST(size_t, record.crs_text_bytes) + 1, 1));
  assert(raw);
  assert(cugeo_raster_dataset_get_crs_text_v1(dataset, raw,
      CAST(size_t, record.crs_text_bytes), &required, &error) == 0);
  assert(required == record.crs_text_bytes);
  assert(strcmp(raw, expected_raw ? expected_raw : "") == 0);
#ifdef __cplusplus
  assert(cugeo::raster::dataset::open(path).crs_text() == (expected_raw ? expected_raw : ""));
#endif
  free(expected_raw);
  free(raw);
  assert(cugeo_raster_dataset_get_crs_definition_v1(dataset, NULL, 0, &required, &error) == 0);
  assert(required > 1);
  const size_t capacity = required;
  char *definition = CAST(char *, malloc(capacity));
  assert(definition);
  definition[0] = 'x';
  assert(cugeo_raster_dataset_get_crs_definition_v1(dataset, definition, 1, &required, &error)
         == CUGEO_RASTER_BUFFER_ERROR);
  assert(definition[0] == 0 && required == capacity);
  assert(cugeo_raster_dataset_get_crs_definition_v1(dataset, definition, capacity, &required, &error) == 0);
  assert(required == strlen(definition) + 1 && required == capacity);
  cugeo_raster_dataset_release_v1(dataset);
  PJ *actual = proj_create(context, definition);
  char authority[32];
  snprintf(authority, sizeof(authority), "EPSG:%u", epsg);
  PJ *reference = proj_create(context, authority);
  assert(actual && reference);
  assert(proj_is_equivalent_to_with_ctx(context, actual, reference, PJ_COMP_EQUIVALENT));
#ifdef __cplusplus
  const auto copied = cugeo::raster::dataset::open(path).crs_definition();
  PJ *facade = proj_create(context, copied.c_str());
  assert(facade && proj_is_equivalent_to_with_ctx(context, facade, reference, PJ_COMP_EQUIVALENT));
  proj_destroy(facade);
#endif
  proj_destroy(actual);
  proj_destroy(reference);
  required = 999;
  definition[0] = 'x';
  assert(cugeo_raster_dataset_get_crs_definition_v1(NULL, definition, capacity, &required, &error)
         == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(required == 0 && definition[0] == 0);
  free(definition);
}

static void check_copied_samples(const char *path) {
  FILE *file = fopen(path, "rb");
  assert(file);
  unsigned char bytes[24], count[2];
  assert(fread(bytes, 1, 8, file) == 8);
  assert(little(bytes, 4) == UINT32_C(0x002a4949));
  assert(fseek(file, CAST(long, little(bytes + 4, 4)), SEEK_SET) == 0);
  assert(fread(count, 1, 2, file) == 2);
  uint32_t offset = 0;
  for (size_t index = 0; index < little(count, 2); ++index) {
    assert(fread(bytes, 1, 12, file) == 12);
    if (little(bytes, 2) == 273) {
      assert(little(bytes + 4, 4) == 1);
      offset = little(bytes + 8, 4);
    }
  }
  assert(offset != 0);
  assert(fseek(file, CAST(long, offset), SEEK_SET) == 0);
  assert(fread(bytes, 1, sizeof(bytes), file) == sizeof(bytes));
  for (size_t index = 0; index < 12; ++index)
    assert(little(bytes + index * 2, 2) == index);
  assert(fclose(file) == 0);
}

static void check_writer_session(const char *directory,
                                cugeo_raster_raster_write_profile_v1 *profile,
                                cugeo_raster_native_raster_v1 *source) {
  char path[1024], aborted[1024];
  snprintf(path, sizeof(path), "%s/lifecycle.tif", directory);
  snprintf(aborted, sizeof(aborted), "%s/aborted.tif", directory);
  profile->crs = NULL;
  profile->transform_present = 0;
  memset(profile->transform, 0, sizeof(profile->transform));
  profile->pixel_interpretation = CUGEO_RASTER_PIXEL_INTERPRETATION_ABSENT;
  cugeo_raster_writer_session_options options;
  memset(&options, 0, sizeof(options));
  options.abi_size = sizeof(options);
  assert(cugeo_raster_abi_version() == CUGEO_RASTER_ABI_VERSION);
#ifdef __cplusplus
  auto writer = cugeo::raster::raster_writer::create(path, *profile, options);
  assert(writer.is_open() && !writer.receipt().has_value());
  const auto view = cugeo::raster::raster_view<const std::uint16_t>::packed_bip(
      CAST(const uint16_t *, source->data), 12, 4, 3, 1);
  writer.write(view, 24);
  assert(!writer.receipt().has_value());
  assert(fopen(path, "rb") == NULL);
  memset(source->data, 0xff, 24);
  writer.close();
  const auto receipt = writer.receipt();
  assert(receipt.has_value() && receipt->atomically_published && receipt->reopened);
  assert(receipt->budget.borrowed_host_backing_peak_bytes == 24);
  writer.close();
  writer.abort();
  assert(writer.receipt()->file_bytes == receipt->file_bytes);
  {
    auto discarded = cugeo::raster::raster_writer::create(aborted, *profile);
    assert(discarded.is_open());
  }
#else
  cugeo_raster_error error = {sizeof(cugeo_raster_error), 0, {0}};
  cugeo_raster_writer_session *writer = NULL;
  assert(cugeo_raster_writer_session_create(path, profile, NULL, 0, &options, &writer, &error) == 0);
  assert(writer != NULL);
  cugeo_raster_raster_write_receipt_v1 receipt;
  memset(&receipt, 0, sizeof(receipt));
  receipt.abi_size = sizeof(receipt);
  uint32_t present = 99;
  assert(cugeo_raster_writer_session_get_receipt(writer, &receipt, &present, &error) == 0 && present == 0);
  assert(cugeo_raster_writer_session_write(writer, source, 24, 0, &error) == 0);
  assert(fopen(path, "rb") == NULL);
  memset(source->data, 0xff, 24);
  assert(cugeo_raster_writer_session_close(writer, &error) == 0);
  assert(cugeo_raster_writer_session_get_receipt(writer, &receipt, &present, &error) == 0 && present == 1);
  assert(receipt.atomically_published && receipt.reopened);
  assert(receipt.budget.borrowed_host_backing_peak_bytes == 24);
  assert(cugeo_raster_writer_session_close(writer, &error) == 0);
  assert(cugeo_raster_writer_session_abort(writer, &error) == 0);
  assert(cugeo_raster_writer_session_write(writer, source, 24, 0, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  cugeo_raster_writer_session_release(writer);
  writer = NULL;
  assert(cugeo_raster_writer_session_create(aborted, profile, NULL, 0, &options, &writer, &error) == 0);
  cugeo_raster_writer_session_release(writer);
#endif
  assert(fopen(aborted, "rb") == NULL);
  check_copied_samples(path);
  assert(remove(path) == 0);
}

int main(int argc, char **argv) {
  assert(argc == 3);
  PJ_CONTEXT *context = proj_context_create();
  assert(context);
  proj_context_set_enable_network(context, 0);
  const char *definitions[] = {"EPSG:6318", "EPSG:4326", "EPSG:32631", "OGC:CRS84"};
  const uint32_t codes[] = {6318, 4326, 32631, 4326};
  uint16_t pixels[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  cugeo_raster_write_band_metadata_v1 band;
  cugeo_raster_raster_write_profile_v1 profile;
  cugeo_raster_native_raster_v1 source;
  memset(&band, 0, sizeof(band));
  memset(&profile, 0, sizeof(profile));
  memset(&source, 0, sizeof(source));
  band.abi_size = sizeof(band);
  band.color_interpretation = CUGEO_RASTER_COLOR_GRAY;
  profile.abi_size = sizeof(profile);
  profile.driver = CUGEO_RASTER_WRITE_DRIVER_GEOTIFF;
  profile.sample_type = CUGEO_RASTER_SAMPLE_UINT16;
  profile.width = source.width = 4;
  profile.height = source.height = 3;
  profile.band_count = source.bands = 1;
  profile.band_metadata = &band;
  profile.transform_present = 1;
  profile.pixel_interpretation = CUGEO_RASTER_PIXEL_INTERPRETATION_AREA;
  profile.transform[1] = 1;
  profile.transform[5] = -1;
  profile.block_layout = CUGEO_RASTER_BLOCK_LAYOUT_STRIPS;
  profile.rows_per_strip = 3;
  profile.compression = CUGEO_RASTER_COMPRESSION_NONE;
  source.abi_size = sizeof(source);
  source.sample_type = CUGEO_RASTER_SAMPLE_UINT16;
  source.residency = CUGEO_RASTER_RESIDENCY_HOST;
  source.data = pixels;
  source.extent_bytes = sizeof(pixels);
  source.row_stride_bytes = 8;
  source.pixel_stride_bytes = source.band_stride_bytes = 2;
  for (size_t index = 0; index < sizeof(codes) / sizeof(*codes); ++index) {
    PJ *reference = proj_create(context, definitions[index]);
    assert(reference);
    const uint32_t model = proj_get_type(reference) == PJ_TYPE_GEOGRAPHIC_2D_CRS ? 2u : 1u;
    proj_destroy(reference);
    char borrowed[32], path[1024];
    snprintf(borrowed, sizeof(borrowed), "%s", definitions[index]);
    snprintf(path, sizeof(path), "%s/native-%zu.tif", argv[1], index);
    profile.crs = borrowed;
#ifdef __cplusplus
    const auto view = cugeo::raster::raster_view<const std::uint16_t>::packed_bip(pixels, 12, 4, 3, 1);
    auto plan = cugeo::raster::raster_write_plan::create(profile, view);
    memset(borrowed, 0, sizeof(borrowed));
    plan.write(path, view, sizeof(pixels));
#else
    cugeo_raster_raster_write_plan *plan = NULL;
    cugeo_raster_error error = {sizeof(cugeo_raster_error), 0, {0}};
    assert(cugeo_raster_raster_write_plan_create_v1(&profile, &source, &plan, &error) == 0);
    assert(plan);
    memset(borrowed, 0, sizeof(borrowed));
    cugeo_raster_raster_write_receipt_v1 receipt;
    memset(&receipt, 0, sizeof(receipt));
    receipt.abi_size = sizeof(receipt);
    assert(cugeo_raster_raster_write_plan_execute_v1(plan, path, &source, sizeof(pixels), 0, &receipt, &error) == 0);
    cugeo_raster_raster_write_plan_release_v1(plan);
#endif
    check_keys(path, model, codes[index]);
    check_metadata(path, codes[index], context);
  }
  for (size_t index = 0; index < 3; ++index) {
    const char *unsupported[] = {"EPSG:4979", "EPSG:7405", "EPSG:5703"};
    profile.crs = unsupported[index];
    cugeo_raster_raster_write_plan *plan = NULL;
    cugeo_raster_error error = {sizeof(cugeo_raster_error), 0, {0}};
    assert(cugeo_raster_raster_write_plan_create_v1(&profile, &source, &plan, &error) == CUGEO_RASTER_UNSUPPORTED);
    assert(plan == NULL);
  }
  check_metadata(argv[2], 32631, context);
  check_writer_session(argv[1], &profile, &source);
  proj_context_destroy(context);
  puts("native CRS writer: four independent model/key cases, three capability refusals and borrowed-definition ownership passed");
  return 0;
}
