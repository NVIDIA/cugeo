// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/raster/raster.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                        \
  do {                                                                          \
    if (!(condition)) {                                                          \
      fprintf(stderr, "typed ABI check failed at %s:%d: %s\n", __FILE__,      \
              __LINE__, #condition);                                             \
      exit_code = 1;                                                             \
      goto cleanup;                                                              \
    }                                                                            \
  } while (0)

static int has_asset_detail(const cugeo_raster_metadata *metadata,
                            const char *domain, const char *key,
                            const char *value, cugeo_raster_error *error) {
  size_t domains = 0, bands = 0, required = 0;
  uint32_t discovery = 0;
  cugeo_raster_metadata_domain_v1 info = {.abi_size = sizeof(info)};
  char text[64];
  if (cugeo_raster_metadata_get_counts_v1(metadata, &domains, &bands, &discovery, error) !=
          CUGEO_RASTER_SUCCESS || domains != 1 ||
      cugeo_raster_metadata_get_domain_name_v1(metadata, 0, text, sizeof(text), &required,
                                              error) != CUGEO_RASTER_SUCCESS ||
      strcmp(text, domain) != 0 ||
      cugeo_raster_metadata_get_domain_v1(metadata, 0, &info, error) != CUGEO_RASTER_SUCCESS) {
    return 0;
  }
  for (size_t item = 0; item < info.item_count; ++item) {
    if (cugeo_raster_metadata_get_item_v1(metadata, 0, item, CUGEO_RASTER_METADATA_ITEM_KEY,
                                          text, sizeof(text), &required, error) ==
            CUGEO_RASTER_SUCCESS && strcmp(text, key) == 0) {
      return cugeo_raster_metadata_get_item_v1(metadata, 0, item, CUGEO_RASTER_METADATA_ITEM_VALUE,
                                               text, sizeof(text), &required, error) ==
                 CUGEO_RASTER_SUCCESS && strcmp(text, value) == 0;
    }
  }
  return 0;
}

int main(void) {
  const char *path = "tests/data/sentinel2_bgr_10m_1001x1001.tif";
  cugeo_raster_error error = {.abi_size = sizeof(error)};
  cugeo_raster_dataset *dataset = NULL;
  cugeo_raster_sentinel2_product *safe = NULL;
  cugeo_raster_sentinel2_subdataset *safe_group = NULL;
  cugeo_raster_sentinel2_reader *safe_reader = NULL;
  cugeo_raster_jpeg2000_source *safe_band = NULL;
  cugeo_raster_jpeg2000_source *safe_tci = NULL;
  cugeo_raster_metadata *safe_details = NULL;
  cugeo_raster_jpeg2000_source *safe_aux = NULL;
  cugeo_raster_sample_minimum_prepared *sample_minimum = NULL;
  cugeo_raster_read_batch_plan *batch_plan = NULL;
  cugeo_raster_read_batch_cancellation *batch_cancellation = NULL;
  cugeo_raster_prepared_layout_copy_host *prepared_layout_copy = NULL;
  char *json = NULL;
  char *geo_ascii = NULL;
  char *safe_xml = NULL;
  int exit_code = 0;

  CHECK(cugeo_raster_sentinel2_product_open_v1(
            "tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE", &safe, &error) ==
        CUGEO_RASTER_SUCCESS);
  cugeo_raster_sentinel2_info_v1 catalog_info;
  memset(&catalog_info, 0xa5, sizeof(catalog_info));
  catalog_info.abi_size = 40;
  catalog_info.flags = 0;
  unsigned char catalog_before[sizeof(catalog_info)];
  memcpy(catalog_before, &catalog_info, sizeof(catalog_info));
  CHECK(cugeo_raster_sentinel2_product_info_v1(safe, &catalog_info, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(catalog_before, &catalog_info, sizeof(catalog_info)) == 0);
  catalog_info.abi_size = sizeof(catalog_info);
  CHECK(cugeo_raster_sentinel2_product_info_v1(safe, &catalog_info, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(catalog_info.has_epsg == 1 && catalog_info.epsg == 32619);
  cugeo_raster_sentinel2_band_metadata_v1 safe_metadata = {
      .abi_size = 152};
  unsigned char metadata_before[sizeof(safe_metadata)];
  memcpy(metadata_before, &safe_metadata, sizeof(safe_metadata));
  CHECK(cugeo_raster_sentinel2_product_open_band_v1(
            safe, "B02", 10, &safe_metadata, &safe_band, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(safe_band == NULL);
  CHECK(memcmp(metadata_before, &safe_metadata, sizeof(safe_metadata)) == 0);
  safe_metadata.abi_size = sizeof(safe_metadata);
  CHECK(cugeo_raster_sentinel2_product_open_band_v1(
            safe, "B02", 10, &safe_metadata, &safe_band, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(safe_metadata.has_epsg == 1 && safe_metadata.epsg == 32619);
  CHECK(safe_metadata.has_transform == 1);
  CHECK(safe_metadata.transform[0] == 300000.0 && safe_metadata.transform[1] == 10.0 &&
        safe_metadata.transform[2] == 0.0 && safe_metadata.transform[3] == 4700040.0 &&
        safe_metadata.transform[4] == 0.0 && safe_metadata.transform[5] == -10.0);
  CHECK(safe_metadata.has_quantification == 1 && safe_metadata.quantification == 10000.0);
  CHECK(safe_metadata.source_offset_state == CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NUMERIC);
  CHECK(safe_metadata.source_offset_value == -1000.0);
  CHECK(safe_metadata.has_conversion == 1);
  CHECK(safe_metadata.scale == 0.0001 && safe_metadata.offset == -0.1);
  const char *safe_names[] = {"B02", "B02"};
  CHECK(cugeo_raster_sentinel2_product_open_bands_v1(
            safe, safe_names, 0, 10, &safe_reader, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT && safe_reader == NULL);
  CHECK(cugeo_raster_sentinel2_product_open_bands_v1(
            safe, safe_names, 2, 10, &safe_reader, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(cugeo_raster_sentinel2_product_close_v1(&safe, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(safe == NULL);
  CHECK(cugeo_raster_sentinel2_reader_band_v1(safe_reader, 1, &safe_metadata, &error) ==
        CUGEO_RASTER_SUCCESS && strcmp(safe_metadata.name, "B02") == 0);
  CHECK(cugeo_raster_sentinel2_reader_band_v1(safe_reader, 2, &safe_metadata, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(cugeo_raster_sentinel2_reader_close_v1(&safe_reader, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(safe_reader == NULL);
  cugeo_raster_jpeg2000_info_v1 safe_info = {.abi_size = sizeof(safe_info)};
  CHECK(cugeo_raster_jpeg2000_source_info_v1(safe_band, &safe_info, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(safe_info.width == 12 && safe_info.height == 6);

  CHECK(cugeo_raster_sentinel2_product_open_v1(
            "tests/data/sentinel2_safe/SUBDATASETS/L2A.SAFE", &safe, &error) ==
        CUGEO_RASTER_SUCCESS);
  size_t asset_count = 0;
  CHECK(cugeo_raster_sentinel2_product_asset_count_v1(safe, &asset_count, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(asset_count == 11);
  cugeo_raster_sentinel2_asset_descriptor_v1 asset = {.abi_size = sizeof(asset)};
  size_t asset_path_size = 0;
  CHECK(cugeo_raster_sentinel2_product_get_asset_v1(
            safe, 0, &asset, NULL, 0, &asset_path_size, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(asset.kind == CUGEO_RASTER_SENTINEL2_ASSET_TCI &&
        asset.resolution_metres == 10 && asset.present == 1 && asset_path_size > 1);
  cugeo_raster_sentinel2_asset_metadata_v1 tci = {.abi_size = sizeof(tci)};
  CHECK(cugeo_raster_sentinel2_product_open_asset(
            safe, asset.kind, 11, &tci, &safe_tci, &safe_details, &error) == CUGEO_RASTER_UNSUPPORTED);
  CHECK(safe_tci == NULL && safe_details == NULL);
  CHECK(cugeo_raster_sentinel2_product_open_asset(
            safe, asset.kind, 0, &tci, &safe_tci, &safe_details, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(tci.resolution_metres == 10 && tci.epsg == 32619 && tci.has_transform == 1);
  cugeo_raster_metadata_release_v1(safe_details);
  safe_details = NULL;
  cugeo_raster_sentinel2_asset_metadata_v1 aux = {.abi_size = sizeof(aux)};
  CHECK(cugeo_raster_sentinel2_product_open_asset(
            safe, CUGEO_RASTER_SENTINEL2_ASSET_SCL, 20, &aux, &safe_aux, &safe_details, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(aux.has_nodata == 1 && aux.nodata == 0 && !aux.has_quantification);
  CHECK(has_asset_detail(safe_details, "SCENE_CLASSIFICATION", "6", "SC_WATER", &error));
  cugeo_raster_jpeg2000_source_release(safe_aux);
  safe_aux = NULL;
  cugeo_raster_metadata_release_v1(safe_details);
  safe_details = NULL;
  CHECK(cugeo_raster_sentinel2_product_open_asset(
            safe, CUGEO_RASTER_SENTINEL2_ASSET_WVP, 60, &aux, &safe_aux, &safe_details, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(aux.has_quantification == 1 && aux.quantification == 1000.0);
  CHECK(has_asset_detail(safe_details, "", "UNITS", "cm", &error));
  CHECK(cugeo_raster_sentinel2_product_close_v1(&safe, &error) == CUGEO_RASTER_SUCCESS);
  cugeo_raster_jpeg2000_info_v1 tci_info = {.abi_size = sizeof(tci_info)};
  CHECK(cugeo_raster_jpeg2000_source_info_v1(safe_tci, &tci_info, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(tci_info.components == 3 && tci_info.precision == 8);
  CHECK(tci_info.width == 384 && tci_info.height == 192);

  CHECK(cugeo_raster_sentinel2_product_open_v1(
            "tests/data/sentinel2_safe/SUBDATASETS/L1C.SAFE", &safe, &error) ==
        CUGEO_RASTER_SUCCESS);
  size_t product_baseline_bytes = 0;
  char product_baseline[6] = "dirty";
  CHECK(cugeo_raster_sentinel2_product_get_processing_baseline_v1(
            safe, NULL, 0, &product_baseline_bytes, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(product_baseline_bytes == sizeof(product_baseline));
  CHECK(cugeo_raster_sentinel2_product_get_processing_baseline_v1(
            safe, product_baseline, sizeof(product_baseline) - 1, &product_baseline_bytes, &error) ==
        CUGEO_RASTER_BUFFER_ERROR);
  CHECK(product_baseline[0] == '\0' && product_baseline_bytes == sizeof(product_baseline));
  CHECK(cugeo_raster_sentinel2_product_get_processing_baseline_v1(
            safe, product_baseline, sizeof(product_baseline), &product_baseline_bytes, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(strcmp(product_baseline, "05.13") == 0);
  size_t groups = 0;
  CHECK(cugeo_raster_sentinel2_product_subdataset_count_v1(safe, &groups, &error) ==
        CUGEO_RASTER_SUCCESS && groups == 4);
  cugeo_raster_sentinel2_subdataset_id_v1 group_id = {.abi_size = sizeof(group_id)};
  size_t xml_bytes = 0;
  CHECK(cugeo_raster_sentinel2_product_get_subdataset_v1(
            safe, 0, &group_id, NULL, 0, &xml_bytes, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(group_id.level == CUGEO_RASTER_SENTINEL2_LEVEL_L1C &&
        group_id.selector == CUGEO_RASTER_SENTINEL2_SUBDATASET_10M && group_id.epsg == 32619);
  CHECK(xml_bytes > 1);
  safe_xml = malloc(xml_bytes);
  CHECK(safe_xml != NULL);
  CHECK(cugeo_raster_sentinel2_product_get_subdataset_v1(
            safe, 0, &group_id, safe_xml, xml_bytes - 1, &xml_bytes, &error) ==
        CUGEO_RASTER_BUFFER_ERROR && safe_xml[0] == '\0');
  CHECK(cugeo_raster_sentinel2_product_get_subdataset_v1(
            safe, 0, &group_id, safe_xml, xml_bytes, &xml_bytes, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(cugeo_raster_sentinel2_product_close_v1(&safe, &error) == CUGEO_RASTER_SUCCESS);
  cugeo_raster_sentinel2_subdataset_id_v1 wrong = group_id;
  wrong.abi_size--;
  CHECK(cugeo_raster_sentinel2_subdataset_open_v1(&wrong, safe_xml, &safe_group, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT && safe_group == NULL);
  wrong = group_id;
  wrong.reserved0 = 1;
  CHECK(cugeo_raster_sentinel2_subdataset_open_v1(&wrong, safe_xml, &safe_group, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT && safe_group == NULL);
  wrong = group_id;
  wrong.selector = UINT32_MAX;
  CHECK(cugeo_raster_sentinel2_subdataset_open_v1(&wrong, safe_xml, &safe_group, &error) ==
        CUGEO_RASTER_UNSUPPORTED && safe_group == NULL);
  CHECK(cugeo_raster_sentinel2_subdataset_open_v1(&group_id, safe_xml, &safe_group, &error) ==
        CUGEO_RASTER_SUCCESS);
  cugeo_raster_sentinel2_subdataset_info_v1 group_info = {.abi_size = sizeof(group_info)};
  CHECK(cugeo_raster_sentinel2_subdataset_get_info_v1(safe_group, &group_info, &error) ==
        CUGEO_RASTER_SUCCESS && group_info.band_count == 4 && group_info.resolution_metres == 10);
  char group_baseline[6] = "";
  size_t group_baseline_bytes = 0;
  CHECK(cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1(
            safe_group, NULL, 0, &group_baseline_bytes, &error) == CUGEO_RASTER_SUCCESS &&
        group_baseline_bytes == sizeof(group_baseline));
  memcpy(group_baseline, "stale", sizeof(group_baseline));
  group_baseline_bytes = 999;
  CHECK(cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1(
            NULL, group_baseline, sizeof(group_baseline), &group_baseline_bytes, &error) ==
            CUGEO_RASTER_INVALID_ARGUMENT &&
        group_baseline[0] == '\0' && group_baseline_bytes == 0);
  memcpy(group_baseline, "stale", sizeof(group_baseline));
  group_baseline_bytes = 999;
  CHECK(cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1(
            safe_group, group_baseline, sizeof(group_baseline) - 1, &group_baseline_bytes,
            &error) == CUGEO_RASTER_BUFFER_ERROR && group_baseline[0] == '\0' &&
        group_baseline_bytes == sizeof(group_baseline));
  CHECK(cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1(
            safe_group, group_baseline, sizeof(group_baseline), &group_baseline_bytes,
            &error) == CUGEO_RASTER_SUCCESS && strcmp(group_baseline, "05.13") == 0);
  const size_t group_indexes[] = {3, 3};
  CHECK(cugeo_raster_sentinel2_subdataset_select_bands_v1(
            safe_group, group_indexes, 2, &safe_reader, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(cugeo_raster_sentinel2_subdataset_close_v1(&safe_group, &error) ==
        CUGEO_RASTER_SUCCESS && safe_group == NULL);
  CHECK(cugeo_raster_sentinel2_reader_band_v1(safe_reader, 1, &safe_metadata, &error) ==
        CUGEO_RASTER_SUCCESS && strcmp(safe_metadata.name, "B02") == 0);
  CHECK(cugeo_raster_sentinel2_reader_close_v1(&safe_reader, &error) ==
        CUGEO_RASTER_SUCCESS && safe_reader == NULL);

  cugeo_raster_sample_minimum_spec_v1 sample_minimum_spec = {
      .abi_size = sizeof(sample_minimum_spec),
      .destination_width = 2,
      .destination_height = 2,
      .interpolation = CUGEO_RASTER_NEAREST};
  for (size_t scene = 0; scene < 4; ++scene) {
    sample_minimum_spec.destination_to_source[scene * 6 + 1] = 1.0;
    sample_minimum_spec.destination_to_source[scene * 6 + 5] = 1.0;
  }
  sample_minimum =
      (cugeo_raster_sample_minimum_prepared *)(uintptr_t)1;
  CHECK(cugeo_raster_sample_minimum_prepare_cuda_v1(
            &sample_minimum_spec, 1, &sample_minimum, &error) ==
        CUGEO_RASTER_CUDA_UNAVAILABLE);
  CHECK(sample_minimum == NULL);

  uint16_t layout_source[4 * 8 * 3];
  uint16_t layout_destination[4 * 8 * 3];
  for (size_t index = 0; index < 4 * 8 * 3; ++index) {
    layout_source[index] = (uint16_t)(index * 17u + 3u);
    layout_destination[index] = UINT16_C(0xdead);
  }
  cugeo_raster_layout_copy_io_v1 layout_io = {
      .abi_size = sizeof(layout_io),
      .source_residency = CUGEO_RASTER_RESIDENCY_HOST,
      .destination_residency = CUGEO_RASTER_RESIDENCY_HOST,
      .source = {.abi_size = sizeof(cugeo_raster_raster_v1),
                 .dtype = CUGEO_RASTER_UINT16,
                 .data = layout_source,
                 .extent_bytes = sizeof(layout_source),
                 .width = 8,
                 .height = 4,
                 .bands = 3,
                 .row_stride_bytes = 8 * 3 * sizeof(uint16_t),
                 .pixel_stride_bytes = 3 * sizeof(uint16_t),
                 .band_stride_bytes = sizeof(uint16_t)},
      .destination = {.abi_size = sizeof(cugeo_raster_raster_v1),
                      .dtype = CUGEO_RASTER_UINT16,
                      .data = layout_destination,
                      .extent_bytes = sizeof(layout_destination),
                      .width = 8,
                      .height = 4,
                      .bands = 3,
                      .row_stride_bytes = 8 * sizeof(uint16_t),
                      .pixel_stride_bytes = sizeof(uint16_t),
                      .band_stride_bytes = 4 * 8 * sizeof(uint16_t)}};
  cugeo_raster_prepared_layout_copy_options_v1 layout_options = {
      .abi_size = sizeof(layout_options),
      .policy = CUGEO_RASTER_PREPARED_LAYOUT_COPY_REQUIRE_THREADED,
      .max_workers = 2,
      .parallel_threshold_bytes = 0,
      .memory_budget_bytes = UINT64_MAX};
  cugeo_raster_prepared_layout_copy_memory_v1 layout_memory = {
      .abi_size = sizeof(layout_memory)};
  CHECK(cugeo_raster_prepared_layout_copy_host_memory_v1(
            &layout_io, &layout_options, &layout_memory, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(layout_memory.route ==
        CUGEO_RASTER_PREPARED_LAYOUT_COPY_ROUTE_PERSISTENT_WORKERS);
  CHECK(layout_memory.worker_count == 2);
  CHECK(layout_memory.worker_thread_count == 1);
  CHECK(layout_memory.worker_stack_count == 1);
  CHECK(layout_memory.queue_requested_bytes == 0);
  CHECK(layout_memory.retained_allocation_count == 3);
  CHECK(layout_memory.requested_byte_accounting_is_exact == 1);
  CHECK(layout_memory.allocator_bytes_are_exact == 0);
  CHECK(layout_memory.allocator_bytes_are_measured == 0);
  CHECK(layout_memory.minimum_memory_budget_bytes ==
        layout_memory.total_retained_host_requested_bytes);
  CHECK(layout_memory.required_alignment != 0);

  cugeo_raster_prepared_layout_copy_memory_v1 zero_layout_memory = {
      .abi_size = sizeof(zero_layout_memory)};
  cugeo_raster_prepared_layout_copy_memory_v1 stale_layout_memory;
  memset(&stale_layout_memory, 0xa5, sizeof(stale_layout_memory));
  stale_layout_memory.abi_size = sizeof(stale_layout_memory);
  stale_layout_memory.flags = 0;
  memset(stale_layout_memory.reserved, 0,
         sizeof(stale_layout_memory.reserved));
  CHECK(cugeo_raster_prepared_layout_copy_host_memory_v1(
            &layout_io, NULL, &stale_layout_memory, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(&stale_layout_memory, &zero_layout_memory,
               sizeof(stale_layout_memory)) == 0);

  cugeo_raster_prepared_layout_copy_options_v1 bad_layout_options =
      layout_options;
  bad_layout_options.reserved[2] = 1;
  memset(&stale_layout_memory, 0xa5, sizeof(stale_layout_memory));
  stale_layout_memory.abi_size = sizeof(stale_layout_memory);
  stale_layout_memory.flags = 0;
  memset(stale_layout_memory.reserved, 0,
         sizeof(stale_layout_memory.reserved));
  CHECK(cugeo_raster_prepared_layout_copy_host_memory_v1(
            &layout_io, &bad_layout_options, &stale_layout_memory, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(&stale_layout_memory, &zero_layout_memory,
               sizeof(stale_layout_memory)) == 0);

  cugeo_raster_layout_copy_io_v1 bad_layout_io = layout_io;
  bad_layout_io.source.abi_size -= 1;
  memset(&stale_layout_memory, 0xa5, sizeof(stale_layout_memory));
  stale_layout_memory.abi_size = sizeof(stale_layout_memory);
  stale_layout_memory.flags = 0;
  memset(stale_layout_memory.reserved, 0,
         sizeof(stale_layout_memory.reserved));
  CHECK(cugeo_raster_prepared_layout_copy_host_memory_v1(
            &bad_layout_io, &layout_options, &stale_layout_memory, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(&stale_layout_memory, &zero_layout_memory,
               sizeof(stale_layout_memory)) == 0);

  memset(&stale_layout_memory, 0xa5, sizeof(stale_layout_memory));
  stale_layout_memory.abi_size = sizeof(stale_layout_memory) - 1;
  unsigned char stale_layout_memory_before[sizeof(stale_layout_memory)];
  memcpy(stale_layout_memory_before, &stale_layout_memory,
         sizeof(stale_layout_memory));
  CHECK(cugeo_raster_prepared_layout_copy_host_memory_v1(
            &layout_io, &layout_options, &stale_layout_memory, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(&stale_layout_memory, stale_layout_memory_before,
               sizeof(stale_layout_memory)) == 0);

  union {
    uint64_t alignment;
    unsigned char bytes[sizeof(cugeo_raster_prepared_layout_copy_memory_v1)];
  } create_alias;
  memset(create_alias.bytes, 0xa5, sizeof(create_alias.bytes));
  memcpy(create_alias.bytes, &zero_layout_memory, sizeof(zero_layout_memory));
  unsigned char create_alias_before[sizeof(create_alias.bytes)];
  memcpy(create_alias_before, create_alias.bytes, sizeof(create_alias.bytes));
  CHECK(cugeo_raster_prepared_layout_copy_host_create_v1(
            &layout_io, &layout_options,
            (cugeo_raster_prepared_layout_copy_host **)create_alias.bytes,
            (cugeo_raster_prepared_layout_copy_memory_v1 *)create_alias.bytes,
            &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(create_alias.bytes, create_alias_before,
               sizeof(create_alias.bytes)) == 0);

  layout_options.memory_budget_bytes =
      layout_memory.minimum_memory_budget_bytes - 1;
  cugeo_raster_prepared_layout_copy_host *rejected_layout_copy =
      (cugeo_raster_prepared_layout_copy_host *)(uintptr_t)1;
  cugeo_raster_prepared_layout_copy_memory_v1 rejected_memory;
  memset(&rejected_memory, 0xa5, sizeof(rejected_memory));
  rejected_memory.abi_size = sizeof(rejected_memory);
  rejected_memory.flags = 0;
  memset(rejected_memory.reserved, 0, sizeof(rejected_memory.reserved));
  CHECK(cugeo_raster_prepared_layout_copy_host_create_v1(
            &layout_io, &layout_options, &rejected_layout_copy,
            &rejected_memory, &error) == CUGEO_RASTER_RESOURCE_LIMIT);
  CHECK(rejected_layout_copy == NULL);
  CHECK(memcmp(&rejected_memory, &zero_layout_memory,
               sizeof(rejected_memory)) == 0);
  for (size_t index = 0; index < 4 * 8 * 3; ++index) {
    CHECK(layout_destination[index] == UINT16_C(0xdead));
  }

  layout_options.memory_budget_bytes =
      layout_memory.minimum_memory_budget_bytes;
  layout_memory.abi_size = sizeof(layout_memory);
  CHECK(cugeo_raster_prepared_layout_copy_host_create_v1(
            &layout_io, &layout_options, &prepared_layout_copy, &layout_memory,
            &error) == CUGEO_RASTER_SUCCESS);
  CHECK(prepared_layout_copy != NULL);

  cugeo_raster_prepared_layout_copy_receipt_v1 zero_layout_receipt = {
      .abi_size = sizeof(zero_layout_receipt),
      .copy = {.abi_size = sizeof(cugeo_raster_layout_copy_receipt_v1)}};
  cugeo_raster_prepared_layout_copy_receipt_v1 stale_layout_receipt;
  memset(&stale_layout_receipt, 0xa5, sizeof(stale_layout_receipt));
  stale_layout_receipt.abi_size = sizeof(stale_layout_receipt);
  stale_layout_receipt.flags = 0;
  memset(stale_layout_receipt.reserved, 0,
         sizeof(stale_layout_receipt.reserved));
  stale_layout_receipt.copy.abi_size = sizeof(stale_layout_receipt.copy);
  stale_layout_receipt.copy.flags = 0;
  memset(stale_layout_receipt.copy.reserved, 0,
         sizeof(stale_layout_receipt.copy.reserved));
  bad_layout_io = layout_io;
  bad_layout_io.reserved[0] = 1;
  CHECK(cugeo_raster_prepared_layout_copy_host_execute_v1(
            prepared_layout_copy, &bad_layout_io, &stale_layout_receipt,
            &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(&stale_layout_receipt, &zero_layout_receipt,
               sizeof(stale_layout_receipt)) == 0);

  for (int nested = 0; nested < 2; ++nested) {
    memset(&stale_layout_receipt, 0xa5, sizeof(stale_layout_receipt));
    stale_layout_receipt.abi_size = sizeof(stale_layout_receipt);
    stale_layout_receipt.copy.abi_size = sizeof(stale_layout_receipt.copy);
    if (nested) {
      stale_layout_receipt.copy.abi_size -= 1;
    } else {
      stale_layout_receipt.abi_size -= 1;
    }
    unsigned char before[sizeof(stale_layout_receipt)];
    memcpy(before, &stale_layout_receipt, sizeof(stale_layout_receipt));
    CHECK(cugeo_raster_prepared_layout_copy_host_execute_v1(
              prepared_layout_copy, &layout_io, &stale_layout_receipt,
              &error) == CUGEO_RASTER_INVALID_ARGUMENT);
    CHECK(memcmp(&stale_layout_receipt, before,
                 sizeof(stale_layout_receipt)) == 0);
  }

  union {
    uint64_t alignment;
    unsigned char bytes[sizeof(cugeo_raster_prepared_layout_copy_receipt_v1)];
  } execute_alias;
  memset(execute_alias.bytes, 0xa5, sizeof(execute_alias.bytes));
  memcpy(execute_alias.bytes, &layout_io, sizeof(layout_io));
  unsigned char execute_alias_before[sizeof(execute_alias.bytes)];
  memcpy(execute_alias_before, execute_alias.bytes,
         sizeof(execute_alias.bytes));
  CHECK(cugeo_raster_prepared_layout_copy_host_execute_v1(
            prepared_layout_copy,
            (const cugeo_raster_layout_copy_io_v1 *)execute_alias.bytes,
            (cugeo_raster_prepared_layout_copy_receipt_v1 *)execute_alias.bytes,
            &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(execute_alias.bytes, execute_alias_before,
               sizeof(execute_alias.bytes)) == 0);

  cugeo_raster_prepared_layout_copy_receipt_v1 layout_receipt = {
      .abi_size = sizeof(layout_receipt),
      .copy = {.abi_size = sizeof(cugeo_raster_layout_copy_receipt_v1)}};
  CHECK(cugeo_raster_prepared_layout_copy_host_execute_v1(
            prepared_layout_copy, &layout_io, &layout_receipt, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(layout_receipt.route ==
        CUGEO_RASTER_PREPARED_LAYOUT_COPY_ROUTE_PERSISTENT_WORKERS);
  CHECK(layout_receipt.worker_count == 2);
  CHECK(layout_receipt.copy.path ==
        CUGEO_RASTER_LAYOUT_COPY_PATH_BIP_TO_BSQ_C3);
  CHECK(layout_receipt.execution_allocation_count == 0);
  CHECK(layout_receipt.execution_allocated_bytes == 0);
  CHECK(layout_receipt.retained_host_high_water_bytes ==
        layout_memory.total_retained_host_requested_bytes);
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 8; ++column) {
      for (size_t band = 0; band < 3; ++band) {
        CHECK(layout_destination[band * 4 * 8 + row * 8 + column] ==
              layout_source[(row * 8 + column) * 3 + band]);
      }
    }
  }
  cugeo_raster_prepared_layout_copy_host_release_v1(prepared_layout_copy);
  prepared_layout_copy = NULL;
  cugeo_raster_prepared_layout_copy_host_release_v1(NULL);

  CHECK(cugeo_raster_dataset_open_v1(path, &dataset, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(dataset != NULL);
  CHECK(error.code == CUGEO_RASTER_SUCCESS);
  CHECK(error.message[0] == '\0');

  cugeo_raster_dataset_info_v1 dataset_info = {
      .abi_size = sizeof(dataset_info), .flags = 0};
  CHECK(cugeo_raster_dataset_get_info_v1(dataset, &dataset_info, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(dataset_info.container == CUGEO_RASTER_CONTAINER_CLASSIC_TIFF);
  CHECK(dataset_info.image_count >= 1);
  CHECK(dataset_info.file_size_bytes != 0);
  CHECK(dataset_info.path_bytes == strlen(path) + 1);

  size_t required = 0;
  CHECK(cugeo_raster_dataset_get_path_v1(dataset, NULL, 0, &required, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(required == dataset_info.path_bytes);
  char copied_path[128] = {0};
  CHECK(cugeo_raster_dataset_get_path_v1(dataset, copied_path,
                                     sizeof(copied_path), &required,
                                     &error) == CUGEO_RASTER_SUCCESS);
  CHECK(strcmp(copied_path, path) == 0);

  required = SIZE_MAX;
  CHECK(cugeo_raster_dataset_get_geo_ascii_v1(dataset, NULL, 0, &required,
                                           &error) == CUGEO_RASTER_SUCCESS);
  CHECK(required == dataset_info.geo_ascii_bytes);
  CHECK(required > 1);
  geo_ascii = malloc(required);
  CHECK(geo_ascii != NULL);
  CHECK(cugeo_raster_dataset_get_geo_ascii_v1(dataset, geo_ascii, required,
                                           &required, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(strlen(geo_ascii) + 1 == required);
  CHECK(strstr(geo_ascii, "WGS 84") != NULL);

  cugeo_raster_image_info_v1 image_info = {
      .abi_size = sizeof(image_info), .flags = 0};
  CHECK(cugeo_raster_dataset_get_image_info_v1(dataset, 0, &image_info, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(image_info.width == 1001);
  CHECK(image_info.height == 1001);
  CHECK(image_info.bands == 3);
  CHECK(image_info.sample_type == CUGEO_RASTER_SAMPLE_UINT16);
  CHECK(image_info.band_metadata_count == image_info.bands);
  CHECK(image_info.chunk_count != 0);

  cugeo_raster_band_info_v1 bands[8] = {{0}};
  for (size_t index = 0; index < 8; ++index) {
    bands[index].abi_size = sizeof(cugeo_raster_band_info_v1);
  }
  required = 0;
  CHECK(cugeo_raster_dataset_get_band_info_v1(dataset, 0, NULL, 0, &required,
                                          &error) == CUGEO_RASTER_SUCCESS);
  CHECK(required == image_info.bands);

  for (size_t index = 0; index < required; ++index) {
    bands[index].band_index = UINT64_MAX;
  }
  CHECK(cugeo_raster_dataset_get_band_info_v1(dataset, 0, bands, required - 1,
                                          &required, &error) ==
        CUGEO_RASTER_BUFFER_ERROR);
  for (size_t index = 0; index < required; ++index) {
    CHECK(bands[index].band_index == UINT64_MAX);
  }
  bands[required - 1].flags = 1;
  CHECK(cugeo_raster_dataset_get_band_info_v1(dataset, 0, bands, 8, &required,
                                          &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  for (size_t index = 0; index < required; ++index) {
    CHECK(bands[index].band_index == UINT64_MAX);
  }
  bands[required - 1].flags = 0;
  CHECK(cugeo_raster_dataset_get_band_info_v1(dataset, 0, bands, 8, &required,
                                          &error) == CUGEO_RASTER_SUCCESS);
  for (size_t index = 0; index < required; ++index) {
    CHECK(bands[index].abi_size == sizeof(cugeo_raster_band_info_v1));
    CHECK(bands[index].band_index == index);
    CHECK(bands[index].sample_type == CUGEO_RASTER_SAMPLE_UINT16);
    CHECK(bands[index].bits_per_sample == 16);
  }

  cugeo_raster_georeference_v1 georeference = {
      .abi_size = sizeof(georeference), .flags = 0};
  CHECK(cugeo_raster_dataset_get_georeference_v1(dataset, &georeference, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(georeference.has_transform == 1);

  cugeo_raster_window_v1 window = {.abi_size = sizeof(window),
                               .reserved = 0,
                               .x = 10,
                               .y = 20,
                               .width = 3,
                               .height = 2};
  uint16_t pixels[2][3][3] = {{{0}}};
  cugeo_raster_native_raster_v1 destination = {
      .abi_size = sizeof(destination),
      .sample_type = CUGEO_RASTER_SAMPLE_UINT16,
      .residency = CUGEO_RASTER_RESIDENCY_HOST,
      .data = pixels,
      .extent_bytes = sizeof(pixels),
      .width = 3,
      .height = 2,
      .bands = 3,
      .row_stride_bytes = 18,
      .pixel_stride_bytes = 6,
      .band_stride_bytes = 2,
  };
  cugeo_raster_read_plan_v1 plan = {.abi_size = sizeof(plan), .flags = 0};
  CHECK(cugeo_raster_dataset_plan_read_v1(dataset, 0, &window, &destination, &plan,
                                      &error) == CUGEO_RASTER_SUCCESS);
  CHECK(plan.executable == 1);
  CHECK(plan.backend == CUGEO_RASTER_IO_BACKEND_NATIVE_TIFF);
  CHECK(plan.output_residency == CUGEO_RASTER_RESIDENCY_HOST);
  CHECK(plan.destination_layout == CUGEO_RASTER_LAYOUT_BIP);
  CHECK(plan.selected_chunks != 0);
  CHECK(plan.has_decoded_bytes == 1);
  CHECK(plan.decoded_bytes == 3 * 2 * 3 * sizeof(uint16_t));
  CHECK(plan.chunk_cache_high_water_bytes == 0);
  CHECK(plan.working_memory_high_water_bytes == plan.temporary_bytes);
  CHECK(cugeo_raster_dataset_read_host_v1(dataset, 0, &window, &destination,
                                      &error) == CUGEO_RASTER_SUCCESS);
  CHECK(pixels[0][0][0] != 0 || pixels[0][0][1] != 0 ||
        pixels[0][0][2] != 0);

  cugeo_raster_read_policy_v1 batch_policy = {
      .abi_size = sizeof(batch_policy),
      .backend = CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF,
      .allow_sub_batches = 1,
      .memory_budget_bytes = CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES,
  };
  cugeo_raster_read_request_spec_v1 batch_specs[2] = {{0}};
  for (size_t index = 0; index < 2; ++index) {
    batch_specs[index].abi_size = sizeof(cugeo_raster_read_request_spec_v1);
    batch_specs[index].request_id = 900 + index;
    batch_specs[index].image_index = 0;
    batch_specs[index].window = window;
    batch_specs[index].destination_sample_type = CUGEO_RASTER_SAMPLE_UINT16;
    batch_specs[index].destination_residency = CUGEO_RASTER_RESIDENCY_HOST;
    batch_specs[index].destination_width = 3;
    batch_specs[index].destination_height = 2;
    batch_specs[index].destination_bands = 3;
    batch_specs[index].destination_row_stride_bytes = 18;
    batch_specs[index].destination_pixel_stride_bytes = 6;
    batch_specs[index].destination_band_stride_bytes = 2;
    batch_specs[index].minimum_extent_bytes = 36;
  }
  cugeo_raster_read_batch_plan *empty_batch_plan = (cugeo_raster_read_batch_plan *)1;
  cugeo_raster_read_batch_plan_release_v1(NULL);
  cugeo_raster_read_batch_cancellation_release_v1(NULL);
  CHECK(cugeo_raster_read_batch_cancellation_cancel_v1(NULL, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(cugeo_raster_dataset_plan_reads_v1(dataset, NULL, 0, &batch_policy,
                                       &empty_batch_plan, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(empty_batch_plan == NULL);
  CHECK(cugeo_raster_dataset_plan_reads_v1(dataset, batch_specs, 2, &batch_policy,
                                       &batch_plan, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(batch_plan != NULL);
  cugeo_raster_read_batch_plan_info_v1 batch_info = {
      .abi_size = sizeof(batch_info)};
  CHECK(cugeo_raster_read_batch_plan_get_info_v1(batch_plan, &batch_info, &error) ==
        CUGEO_RASTER_SUCCESS);
  CHECK(batch_info.request_count == 2);
  CHECK(batch_info.unique_blocks > 0);
  CHECK(batch_info.duplicate_blocks > 0);
  CHECK(batch_info.planned_backend == CUGEO_RASTER_IO_BACKEND_NATIVE_TIFF);
  CHECK(batch_info.planned_io_strategy ==
        CUGEO_RASTER_IO_STRATEGY_BOUNDED_CHUNK_STAGING);
  CHECK(batch_info.max_workers == 0);
  CHECK(batch_info.worker_count >= 1 && batch_info.worker_count <= 8);
  cugeo_raster_read_worker_decision_v1 worker_decision = {
      .abi_size = sizeof(worker_decision)};
  CHECK(cugeo_raster_read_batch_plan_worker_decision_v1(
            batch_plan, &worker_decision, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(worker_decision.selection ==
        CUGEO_RASTER_READ_WORKERS_AUTOMATIC_SMALL_OUTPUT);
  CHECK(worker_decision.worker_count == batch_info.worker_count);
  CHECK(worker_decision.output_bytes == batch_info.output_bytes);
  CHECK(worker_decision.automatic_threshold_bytes == 32u * 1024u * 1024u);
  CHECK(worker_decision.candidate_jobs >= worker_decision.worker_count);
  CHECK(batch_info.payload_arena_required_bytes ==
        batch_info.peak_planned_live_bytes);
  CHECK(batch_info.payload_arena_alignment_bytes >= 1);
  CHECK(batch_info.total_retained_host_requested_bytes ==
        batch_info.payload_arena_required_bytes +
            batch_info.schedule_bytes + batch_info.workspace_io_scratch_bytes +
            batch_info.worker_stack_bytes +
            batch_info.worker_queue_requested_bytes);
  CHECK(batch_info.total_retained_host_requested_bytes <=
        batch_info.memory_budget_bytes);
  CHECK(batch_info.retained_allocation_count > 0);
  CHECK(batch_info.retained_heap_memory_resource ==
        CUGEO_RASTER_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR);
  CHECK(batch_info.worker_stack_memory_resource ==
        CUGEO_RASTER_READ_BATCH_MEMORY_SYSTEM_THREAD_STACK);
  CHECK(batch_info.requested_byte_accounting_is_exact == 1);
  CHECK(batch_info.allocator_bytes_are_exact == 0);
  CHECK(batch_info.allocator_bytes_are_measured == 0);
  CHECK(batch_info.chunk_cache_capacity_bytes == 0);
  CHECK(batch_info.chunk_cache_resident_bytes == 0);
  CHECK(batch_info.chunk_cache_high_water_bytes == 0);
  CHECK(batch_info.device_bytes == 0);
  CHECK(batch_info.pinned_host_bytes == 0);
  CHECK(batch_info.host_to_device_transfer_bytes == 0);
  CHECK(batch_info.device_to_host_transfer_bytes == 0);
  CHECK(batch_info.codec_scratch_bytes == 0);
  if (batch_info.worker_count == 1) {
    CHECK(batch_info.worker_stack_count == 0);
    CHECK(batch_info.worker_stack_bytes == 0);
    CHECK(batch_info.worker_queue_requested_bytes == 0);
    CHECK(batch_info.worker_queue_capacity == 0);
  } else {
    CHECK(batch_info.worker_stack_count == batch_info.worker_count);
    CHECK(batch_info.worker_stack_bytes ==
          batch_info.worker_stack_count * UINT64_C(131072));
    CHECK(batch_info.worker_queue_requested_bytes > 0);
    CHECK(batch_info.worker_queue_capacity > 0);
  }
  CHECK(batch_info.has_read_amplification == 1);
  CHECK(batch_info.read_amplification ==
        (double)batch_info.stored_bytes / (double)batch_info.requested_bytes);
  cugeo_raster_read_batch_plan_info_v1 invalid_batch_info = {
      .abi_size = sizeof(invalid_batch_info), .reserved_memory0 = 1};
  CHECK(cugeo_raster_read_batch_plan_get_info_v1(batch_plan, &invalid_batch_info,
                                             &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(invalid_batch_info.abi_size == sizeof(invalid_batch_info));
  CHECK(invalid_batch_info.reserved_memory0 == 0);
  CHECK(invalid_batch_info.plan_id == 0);

  uint16_t batch_pixels[2][2][3][3];
  memset(batch_pixels, 0xff, sizeof(batch_pixels));
  cugeo_raster_read_request_v1 batch_requests[2] = {{0}};
  cugeo_raster_read_result_v1 batch_results[3] = {{0}};
  for (size_t index = 0; index < 2; ++index) {
    batch_requests[index].abi_size = sizeof(cugeo_raster_read_request_v1);
    batch_requests[index].request_id = batch_specs[index].request_id;
    batch_requests[index].image_index = batch_specs[index].image_index;
    batch_requests[index].window = batch_specs[index].window;
    batch_requests[index].destination = destination;
    batch_requests[index].destination.data = batch_pixels[index];
    batch_requests[index].destination.extent_bytes = sizeof(batch_pixels[index]);
    batch_results[index].abi_size = sizeof(cugeo_raster_read_result_v1);
  }
  batch_results[2].abi_size = sizeof(cugeo_raster_read_result_v1);
  batch_results[2].request_id = UINT64_MAX;
  cugeo_raster_read_batch_receipt_v1 batch_receipt = {
      .abi_size = sizeof(batch_receipt)};

  CHECK(cugeo_raster_dataset_read_many_v1(dataset, batch_plan, NULL, 0, NULL, 0,
                                      NULL, &batch_receipt, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  for (size_t index = 0; index < sizeof(batch_pixels) / sizeof(uint16_t);
       ++index) {
    CHECK(((uint16_t *)batch_pixels)[index] == UINT16_MAX);
  }

  batch_receipt.abi_size = sizeof(batch_receipt);
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, NULL, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  for (size_t index = 0; index < sizeof(batch_pixels) / sizeof(uint16_t);
       ++index) {
    CHECK(((uint16_t *)batch_pixels)[index] == UINT16_MAX);
  }

  batch_receipt.abi_size = sizeof(batch_receipt);
  batch_results[0].request_id = UINT64_MAX;
  batch_results[1].request_id = UINT64_MAX;
  batch_receipt.abi_size = sizeof(batch_receipt) - 1;
  batch_receipt.plan_id = UINT64_MAX;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(batch_receipt.abi_size == sizeof(batch_receipt) - 1);
  CHECK(batch_receipt.plan_id == UINT64_MAX);
  CHECK(batch_results[0].request_id == UINT64_MAX);
  CHECK(batch_results[1].request_id == UINT64_MAX);

  batch_receipt.abi_size = sizeof(batch_receipt);
  batch_receipt.flags = 1;
  batch_receipt.plan_id = UINT64_MAX;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(batch_receipt.abi_size == sizeof(batch_receipt));
  CHECK(batch_receipt.flags == 0);
  CHECK(batch_receipt.plan_id == 0);
  CHECK(batch_results[0].request_id == UINT64_MAX);
  CHECK(batch_results[1].request_id == UINT64_MAX);

  batch_receipt.abi_size = sizeof(batch_receipt);
  batch_receipt.plan_id = UINT64_MAX;
  batch_results[1].flags = 1;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(batch_results[0].request_id == UINT64_MAX);
  CHECK(batch_results[1].request_id == UINT64_MAX);
  CHECK(batch_receipt.abi_size == sizeof(batch_receipt));
  CHECK(batch_receipt.plan_id == 0);
  batch_results[1].flags = 0;

  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 1, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(batch_receipt.abi_size == sizeof(batch_receipt));
  CHECK(batch_receipt.request_count == 0);
  CHECK(batch_results[0].request_id == UINT64_MAX);
  CHECK(batch_results[1].request_id == UINT64_MAX);
  for (size_t index = 0; index < sizeof(batch_pixels) / sizeof(uint16_t);
       ++index) {
    CHECK(((uint16_t *)batch_pixels)[index] == UINT16_MAX);
  }

  batch_requests[1].destination.extent_bytes = sizeof(batch_pixels[1]) - 1;
  batch_receipt.abi_size = sizeof(batch_receipt);
  batch_receipt.plan_id = UINT64_MAX;
  for (size_t index = 0; index < 2; ++index) {
    batch_results[index].abi_size = sizeof(cugeo_raster_read_result_v1);
    batch_results[index].request_id = UINT64_MAX;
  }
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(batch_receipt.abi_size == sizeof(batch_receipt));
  CHECK(batch_receipt.plan_id == 0);
  for (size_t index = 0; index < 2; ++index) {
    CHECK(batch_results[index].abi_size == sizeof(cugeo_raster_read_result_v1));
    CHECK(batch_results[index].request_id == 0);
  }
  for (size_t index = 0; index < sizeof(batch_pixels) / sizeof(uint16_t);
       ++index) {
    CHECK(((uint16_t *)batch_pixels)[index] == UINT16_MAX);
  }
  batch_requests[1].destination.extent_bytes = sizeof(batch_pixels[1]);

  cugeo_raster_read_result_v1 aliased_results[2] = {{0}};
  for (size_t index = 0; index < 2; ++index) {
    aliased_results[index].abi_size = sizeof(cugeo_raster_read_result_v1);
    aliased_results[index].request_id = UINT64_MAX - index;
  }
  cugeo_raster_read_result_v1 aliased_results_before[2];
  memcpy(aliased_results_before, aliased_results, sizeof(aliased_results));
  cugeo_raster_read_batch_receipt_v1 batch_receipt_before = batch_receipt;
  batch_requests[0].destination.data = aliased_results;
  batch_requests[0].destination.extent_bytes = sizeof(aliased_results);
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, aliased_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(aliased_results, aliased_results_before,
               sizeof(aliased_results)) == 0);
  CHECK(memcmp(&batch_receipt, &batch_receipt_before,
               sizeof(batch_receipt)) == 0);
  batch_requests[0].destination.data = batch_pixels[0];
  batch_requests[0].destination.extent_bytes = sizeof(batch_pixels[0]);

  cugeo_raster_read_request_v1 batch_requests_before[2];
  memcpy(batch_requests_before, batch_requests, sizeof(batch_requests));
  batch_receipt_before = batch_receipt;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2,
            (cugeo_raster_read_result_v1 *)batch_requests, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(batch_requests, batch_requests_before,
               sizeof(batch_requests)) == 0);
  CHECK(memcmp(&batch_receipt, &batch_receipt_before,
               sizeof(batch_receipt)) == 0);

  cugeo_raster_read_batch_receipt_v1 aliased_receipt = {
      .abi_size = sizeof(aliased_receipt), .plan_id = UINT64_MAX};
  cugeo_raster_read_batch_receipt_v1 aliased_receipt_before = aliased_receipt;
  batch_requests[0].destination.data = &aliased_receipt;
  batch_requests[0].destination.extent_bytes = sizeof(aliased_receipt);
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &aliased_receipt, &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(&aliased_receipt, &aliased_receipt_before,
               sizeof(aliased_receipt)) == 0);

  cugeo_raster_error aliased_error = {
      .abi_size = sizeof(aliased_error),
      .code = UINT32_MAX,
      .message = "unchanged",
  };
  cugeo_raster_error aliased_error_before = aliased_error;
  batch_requests[0].destination.data = &aliased_error;
  batch_requests[0].destination.extent_bytes = sizeof(aliased_error);
  batch_receipt_before = batch_receipt;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &aliased_error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(&aliased_error, &aliased_error_before,
               sizeof(aliased_error)) == 0);
  CHECK(memcmp(&batch_receipt, &batch_receipt_before,
               sizeof(batch_receipt)) == 0);

  batch_requests[0].destination.data = batch_plan;
  batch_requests[0].destination.extent_bytes = sizeof(batch_pixels[0]);
  batch_receipt_before = batch_receipt;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(&batch_receipt, &batch_receipt_before,
               sizeof(batch_receipt)) == 0);
  batch_requests[0].destination.data = batch_pixels[0];
  batch_requests[0].destination.extent_bytes = sizeof(batch_pixels[0]);

  batch_requests[0].destination.data = dataset;
  batch_requests[0].destination.extent_bytes = sizeof(batch_pixels[0]);
  batch_receipt_before = batch_receipt;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(&batch_receipt, &batch_receipt_before,
               sizeof(batch_receipt)) == 0);
  batch_requests[0].destination.data = batch_pixels[0];
  batch_requests[0].destination.extent_bytes = sizeof(batch_pixels[0]);

  CHECK(cugeo_raster_read_batch_cancellation_create_v1(&batch_cancellation,
                                                    &error) == CUGEO_RASTER_SUCCESS);
  CHECK(batch_cancellation != NULL);
  batch_requests[0].destination.data = batch_cancellation;
  batch_requests[0].destination.extent_bytes = sizeof(batch_pixels[0]);
  batch_receipt_before = batch_receipt;
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2,
            batch_cancellation, &batch_receipt, &error) ==
        CUGEO_RASTER_BUFFER_ERROR);
  CHECK(memcmp(&batch_receipt, &batch_receipt_before,
               sizeof(batch_receipt)) == 0);
  batch_requests[0].destination.data = batch_pixels[0];
  batch_requests[0].destination.extent_bytes = sizeof(batch_pixels[0]);
  CHECK(cugeo_raster_read_batch_cancellation_cancel_v1(batch_cancellation,
                                                    &error) == CUGEO_RASTER_SUCCESS);
  batch_receipt.abi_size = sizeof(batch_receipt);
  for (size_t index = 0; index < 2; ++index) {
    batch_results[index].abi_size = sizeof(cugeo_raster_read_result_v1);
  }
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2,
            batch_cancellation, &batch_receipt, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(batch_receipt.completion == CUGEO_RASTER_READ_BATCH_CANCELLED);
  CHECK(batch_receipt.completed_prefix == 0);
  CHECK(batch_receipt.cancelled_requests == 2);
  CHECK(batch_receipt.worker_count == 0);
  CHECK(batch_receipt.active_payload_high_water_bytes == 0);
  CHECK(batch_receipt.retained_plan_requested_bytes ==
        batch_info.total_retained_host_requested_bytes);
  CHECK(batch_receipt.execution_allocation_count == 1);
  CHECK(batch_receipt.execution_allocation_bytes > 0);
  CHECK(batch_receipt.transient_host_high_water_bytes > 0);
  CHECK(batch_receipt.execution_memory_resource ==
        CUGEO_RASTER_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR);
  CHECK(batch_receipt.execution_requested_byte_accounting_is_exact == 1);
  CHECK(batch_receipt.execution_allocator_bytes_are_exact == 0);
  CHECK(batch_receipt.execution_allocator_bytes_are_measured == 0);
  CHECK(batch_receipt.physical_storage_range_count == 0);
  CHECK(batch_receipt.device_bytes == 0);
  CHECK(batch_receipt.pinned_host_bytes == 0);
  CHECK(batch_receipt.host_to_device_transfer_bytes == 0);
  CHECK(batch_receipt.device_to_host_transfer_bytes == 0);
  CHECK(batch_receipt.codec_scratch_bytes == 0);
  for (size_t index = 0; index < 2; ++index) {
    CHECK(batch_results[index].request_id == batch_specs[index].request_id);
    CHECK(batch_results[index].status == CUGEO_RASTER_READ_CANCELLED);
  }
  for (size_t index = 0; index < sizeof(batch_pixels) / sizeof(uint16_t);
       ++index) {
    CHECK(((uint16_t *)batch_pixels)[index] == UINT16_MAX);
  }
  cugeo_raster_read_batch_cancellation_release_v1(batch_cancellation);
  batch_cancellation = NULL;

  batch_receipt.abi_size = sizeof(batch_receipt);
  for (size_t index = 0; index < 2; ++index) {
    batch_results[index].abi_size = sizeof(cugeo_raster_read_result_v1);
  }
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 3, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(batch_receipt.completion == CUGEO_RASTER_READ_BATCH_COMPLETE);
  CHECK(batch_receipt.completed_requests == 2);
  CHECK(batch_receipt.completed_prefix == 2);
  CHECK(batch_receipt.unique_blocks == batch_info.unique_blocks);
  CHECK(batch_receipt.actual_backend == CUGEO_RASTER_IO_BACKEND_NATIVE_TIFF);
  CHECK(batch_receipt.worker_count >= 1);
  CHECK(batch_receipt.worker_count <= batch_info.worker_count);
  CHECK(batch_receipt.active_payload_high_water_bytes > 0);
  CHECK(batch_receipt.active_payload_high_water_bytes <=
        batch_info.payload_arena_required_bytes);
  CHECK(batch_receipt.retained_plan_requested_bytes ==
        batch_info.total_retained_host_requested_bytes);
  CHECK(batch_receipt.execution_allocation_count == 1);
  CHECK(batch_receipt.execution_allocation_bytes > 0);
  CHECK(batch_receipt.transient_host_high_water_bytes > 0);
  CHECK(batch_receipt.execution_memory_resource ==
        CUGEO_RASTER_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR);
  CHECK(batch_receipt.execution_requested_byte_accounting_is_exact == 1);
  CHECK(batch_receipt.execution_allocator_bytes_are_exact == 0);
  CHECK(batch_receipt.execution_allocator_bytes_are_measured == 0);
  CHECK(batch_receipt.physical_storage_range_count > 0);
  CHECK(batch_receipt.device_bytes == 0);
  CHECK(batch_receipt.pinned_host_bytes == 0);
  CHECK(batch_receipt.host_to_device_transfer_bytes == 0);
  CHECK(batch_receipt.device_to_host_transfer_bytes == 0);
  CHECK(batch_receipt.codec_scratch_bytes == 0);
  CHECK(batch_receipt.actual_io_strategy ==
        CUGEO_RASTER_IO_STRATEGY_BOUNDED_CHUNK_STAGING);
  CHECK(batch_receipt.has_read_amplification == 1);
  CHECK(batch_receipt.read_amplification ==
        (double)batch_receipt.stored_bytes /
            (double)batch_receipt.requested_bytes);
  for (size_t index = 0; index < 2; ++index) {
    CHECK(batch_results[index].request_id == batch_specs[index].request_id);
    CHECK(batch_results[index].status == CUGEO_RASTER_READ_COMPLETED);
  }
  CHECK(batch_results[2].abi_size == sizeof(cugeo_raster_read_result_v1));
  CHECK(batch_results[2].request_id == UINT64_MAX);
  CHECK(memcmp(batch_pixels[0], batch_pixels[1], sizeof(batch_pixels[0])) == 0);

  /* The exact addressed spans are adjacent, while both caller-declared
   * allocation extents overlap. The C boundary must narrow the simultaneous
   * Rust views to the addressed spans rather than aliasing the full extents. */
  uint16_t oversized_extent_pixels[54];
  for (size_t index = 0; index < 54; ++index) {
    oversized_extent_pixels[index] = UINT16_MAX;
  }
  batch_requests[0].destination.data = oversized_extent_pixels;
  batch_requests[0].destination.extent_bytes =
      sizeof(oversized_extent_pixels);
  batch_requests[1].destination.data = oversized_extent_pixels + 18;
  batch_requests[1].destination.extent_bytes =
      sizeof(oversized_extent_pixels) - 18 * sizeof(uint16_t);
  batch_receipt.abi_size = sizeof(batch_receipt);
  for (size_t index = 0; index < 2; ++index) {
    batch_results[index].abi_size = sizeof(cugeo_raster_read_result_v1);
  }
  CHECK(cugeo_raster_dataset_read_many_v1(
            dataset, batch_plan, batch_requests, 2, batch_results, 2, NULL,
            &batch_receipt, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(batch_receipt.completion == CUGEO_RASTER_READ_BATCH_COMPLETE);
  CHECK(memcmp(oversized_extent_pixels, oversized_extent_pixels + 18,
               18 * sizeof(uint16_t)) == 0);
  for (size_t index = 36; index < 54; ++index) {
    CHECK(oversized_extent_pixels[index] == UINT16_MAX);
  }

  cugeo_raster_read_batch_plan_release_v1(batch_plan);
  batch_plan = NULL;
  batch_specs[1].reserved[3] = 1;
  CHECK(cugeo_raster_dataset_plan_reads_v1(dataset, batch_specs, 2, &batch_policy,
                                       &batch_plan, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(batch_plan == NULL);
  batch_specs[1].reserved[3] = 0;
  batch_policy.max_workers = 9;
  CHECK(cugeo_raster_dataset_plan_reads_v1(dataset, batch_specs, 2, &batch_policy,
                                       &batch_plan, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(batch_plan == NULL);
  batch_policy.max_workers = 0;

  uint16_t bsq_pixels[3][2][3] = {{{0}}};
  cugeo_raster_native_raster_v1 bsq_destination = destination;
  bsq_destination.data = bsq_pixels;
  bsq_destination.extent_bytes = sizeof(bsq_pixels);
  bsq_destination.row_stride_bytes = 6;
  bsq_destination.pixel_stride_bytes = 2;
  bsq_destination.band_stride_bytes = 12;
  cugeo_raster_read_plan_v1 bsq_plan = {.abi_size = sizeof(bsq_plan), .flags = 0};
  CHECK(cugeo_raster_dataset_plan_read_v1(dataset, 0, &window, &bsq_destination,
                                      &bsq_plan, &error) == CUGEO_RASTER_SUCCESS);
  CHECK(bsq_plan.executable == 1);
  CHECK(bsq_plan.destination_layout == CUGEO_RASTER_LAYOUT_BSQ);
  CHECK(bsq_plan.destination_layout_detail ==
        CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BSQ);
  CHECK((bsq_plan.conversions & CUGEO_RASTER_CONVERSION_LAYOUT) != 0);
  CHECK(cugeo_raster_dataset_read_host_v1(dataset, 0, &window, &bsq_destination,
                                      &error) == CUGEO_RASTER_SUCCESS);
  for (size_t band = 0; band < 3; ++band) {
    CHECK(bsq_pixels[band][0][0] == pixels[0][0][band]);
  }

  size_t json_size = 0;
  CHECK(cugeo_raster_raster_source_plan_read(dataset, 0, &window, NULL, 0,
                                         &json_size, &error) ==
        CUGEO_RASTER_SUCCESS);
  json = malloc(json_size);
  CHECK(json != NULL);
  CHECK(cugeo_raster_raster_source_plan_read(dataset, 0, &window, json, json_size,
                                         &json_size, &error) ==
        CUGEO_RASTER_SUCCESS);
  char selected_chunks[64] = {0};
  const int length = snprintf(selected_chunks, sizeof(selected_chunks),
                              "\"selected_chunks\":%llu",
                              (unsigned long long)plan.selected_chunks);
  CHECK(length > 0);
  CHECK((size_t)length < sizeof(selected_chunks));
  CHECK(strstr(json, selected_chunks) != NULL);

  image_info.width = UINT64_MAX;
  CHECK(cugeo_raster_dataset_get_image_info_v1(dataset, UINT64_MAX, &image_info,
                                           &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(image_info.abi_size == sizeof(image_info));
  CHECK(image_info.width == 0);
  CHECK(error.code == CUGEO_RASTER_INVALID_ARGUMENT);

  cugeo_raster_dataset_info_v1 short_info = {
      .abi_size = sizeof(short_info) - 1, .file_size_bytes = UINT64_MAX};
  CHECK(cugeo_raster_dataset_get_info_v1(dataset, &short_info, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(short_info.abi_size == sizeof(short_info) - 1);
  CHECK(short_info.file_size_bytes == UINT64_MAX);

  plan.selected_bytes = UINT64_MAX;
  CHECK(cugeo_raster_dataset_plan_read_v1(dataset, 0, &window, NULL, &plan,
                                      &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(plan.abi_size == sizeof(plan));
  CHECK(plan.selected_bytes == 0);

  uint16_t geo_key = UINT16_MAX;
  CHECK(cugeo_raster_dataset_get_geo_keys_v1(dataset, &geo_key, 1, NULL, &error) ==
        CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(geo_key == 0);
  if (dataset_info.geo_key_count > 1) {
    geo_key = UINT16_MAX;
    required = 0;
    CHECK(cugeo_raster_dataset_get_geo_keys_v1(dataset, &geo_key, 1, &required,
                                           &error) == CUGEO_RASTER_BUFFER_ERROR);
    CHECK(required == dataset_info.geo_key_count);
    CHECK(geo_key == 0);
  }

cleanup:
  cugeo_raster_sentinel2_reader_close_v1(&safe_reader, &error);
  cugeo_raster_sentinel2_subdataset_close_v1(&safe_group, &error);
  free(safe_xml);
  cugeo_raster_jpeg2000_source_release(safe_band);
  cugeo_raster_metadata_release_v1(safe_details);
  cugeo_raster_jpeg2000_source_release(safe_tci);
  cugeo_raster_jpeg2000_source_release(safe_aux);
  cugeo_raster_sentinel2_product_release(safe);
  cugeo_raster_sample_minimum_prepared_release_v1(sample_minimum);
  cugeo_raster_prepared_layout_copy_host_release_v1(prepared_layout_copy);
  free(geo_ascii);
  free(json);
  cugeo_raster_read_batch_cancellation_release_v1(batch_cancellation);
  cugeo_raster_read_batch_plan_release_v1(batch_plan);
  cugeo_raster_dataset_release_v1(dataset);
  return exit_code;
}
