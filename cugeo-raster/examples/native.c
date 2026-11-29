// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                        \
  do {                                                                          \
    if (!(condition)) {                                                          \
      fprintf(stderr, "C golden check failed at %s:%d: %s\n", __FILE__,       \
              __LINE__, #condition);                                             \
      exit_code = 1;                                                             \
      goto cleanup;                                                              \
    }                                                                            \
  } while (0)

#define CHECK_CALL(expression)                                                   \
  do {                                                                          \
    const cugeo_raster_error_code call_status = (expression);                        \
    if (call_status != CUGEO_RASTER_SUCCESS) {                                       \
      fprintf(stderr, "C golden call failed at %s:%d: %s: %s\n", __FILE__,   \
              __LINE__, #expression, error.message);                             \
      exit_code = 1;                                                             \
      goto cleanup;                                                              \
    }                                                                            \
  } while (0)

static const uint16_t expected_first[18] = {
    809, 555, 335, 816, 554, 329, 815, 556, 341,
    803, 555, 330, 801, 550, 331, 791, 543, 333,
};

static const uint16_t expected_second[18] = {
    816, 546, 325, 809, 550, 323, 831, 569, 340,
    799, 548, 334, 814, 557, 340, 810, 560, 342,
};

static int padded_bip_matches(const uint16_t *actual, size_t row_samples,
                              const uint16_t *expected) {
  for (size_t row = 0; row < 2; ++row) {
    for (size_t column = 0; column < 3; ++column) {
      for (size_t band = 0; band < 3; ++band) {
        const size_t logical = (row * 3 + column) * 3 + band;
        const size_t physical = row * row_samples + column * 3 + band;
        if (actual[physical] != expected[logical]) {
          return 0;
        }
      }
    }
  }
  return 1;
}

static int padded_bsq_matches(const uint16_t *actual,
                              const uint16_t *expected) {
  for (size_t row = 0; row < 2; ++row) {
    for (size_t column = 0; column < 3; ++column) {
      for (size_t band = 0; band < 3; ++band) {
        const size_t logical = (row * 3 + column) * 3 + band;
        const size_t physical = band * 9 + row * 4 + column;
        if (actual[physical] != expected[logical]) {
          return 0;
        }
      }
    }
  }
  return 1;
}

static int indices_equal(const uint16_t *values, const size_t *indices,
                         size_t count, uint16_t expected) {
  for (size_t index = 0; index < count; ++index) {
    if (values[indices[index]] != expected) {
      return 0;
    }
  }
  return 1;
}

int main(int argc, char **argv) {
  cugeo_raster_error error = {.abi_size = sizeof(error)};
  cugeo_raster_dataset *dataset = NULL;
  cugeo_raster_read_batch_plan *batch_plan = NULL;
  cugeo_raster_plan *warp_plan = NULL;
  int exit_code = 2;

  uint16_t first_output[20];
  uint16_t second_output[27];
  uint16_t warped_output[24];
  uint8_t warp_status[8];
  const uint16_t padding = UINT16_C(0xdead);
  const uint8_t status_padding = UINT8_C(0xa5);
  const size_t first_padding[] = {9, 19};
  const size_t second_padding[] = {3, 7, 8, 12, 16, 17, 21, 25, 26};
  const size_t warped_padding[] = {9, 10, 11, 21, 22, 23};

  if (argc != 2) {
    fprintf(stderr, "usage: cugeo-raster-c-example input.tif\n");
    return exit_code;
  }

  for (size_t index = 0; index < 20; ++index) {
    first_output[index] = padding;
  }
  for (size_t index = 0; index < 27; ++index) {
    second_output[index] = padding;
  }
  for (size_t index = 0; index < 24; ++index) {
    warped_output[index] = padding;
  }
  memset(warp_status, status_padding, sizeof(warp_status));

  CHECK_CALL(cugeo_raster_dataset_open_v1(argv[1], &dataset, &error));
  CHECK(dataset != NULL);

  cugeo_raster_dataset_info_v1 dataset_info = {.abi_size = sizeof(dataset_info)};
  cugeo_raster_image_info_v1 image_info = {.abi_size = sizeof(image_info)};
  cugeo_raster_georeference_v1 georeference = {
      .abi_size = sizeof(georeference)};
  CHECK_CALL(cugeo_raster_dataset_get_info_v1(dataset, &dataset_info, &error));
  CHECK_CALL(cugeo_raster_dataset_get_image_info_v1(dataset, 0, &image_info,
                                                 &error));
  CHECK_CALL(cugeo_raster_dataset_get_georeference_v1(dataset, &georeference,
                                                   &error));
  CHECK(dataset_info.container == CUGEO_RASTER_CONTAINER_CLASSIC_TIFF);
  CHECK(dataset_info.image_count == 1);
  CHECK(image_info.image_index == 0);
  CHECK(image_info.role == CUGEO_RASTER_IMAGE_ROLE_BASE);
  CHECK(image_info.width == 1001 && image_info.height == 1001);
  CHECK(image_info.bands == 3);
  CHECK(image_info.sample_type == CUGEO_RASTER_SAMPLE_UINT16);
  CHECK(image_info.compression == CUGEO_RASTER_COMPRESSION_NONE);
  CHECK(image_info.planar_configuration == CUGEO_RASTER_PLANAR_CONTIGUOUS);
  CHECK((image_info.properties & CUGEO_RASTER_IMAGE_HOST_READ_SUPPORTED) != 0);
  CHECK(georeference.has_transform == 1);
  CHECK(georeference.has_epsg == 1 && georeference.epsg == 32631);
  CHECK(georeference.transform[0] == 590520.0);
  CHECK(georeference.transform[1] == 10.0);
  CHECK(georeference.transform[2] == 0.0);
  CHECK(georeference.transform[3] == 5790630.0);
  CHECK(georeference.transform[4] == 0.0);
  CHECK(georeference.transform[5] == -10.0);

  const cugeo_raster_window_v1 first_window = {
      .abi_size = sizeof(first_window),
      .x = 10,
      .y = 20,
      .width = 3,
      .height = 2,
  };
  const cugeo_raster_window_v1 second_window = {
      .abi_size = sizeof(second_window),
      .x = 13,
      .y = 20,
      .width = 3,
      .height = 2,
  };
  const cugeo_raster_native_raster_v1 first_destination = {
      .abi_size = sizeof(first_destination),
      .sample_type = CUGEO_RASTER_SAMPLE_UINT16,
      .residency = CUGEO_RASTER_RESIDENCY_HOST,
      .data = first_output,
      .extent_bytes = sizeof(first_output),
      .width = 3,
      .height = 2,
      .bands = 3,
      .row_stride_bytes = 20,
      .pixel_stride_bytes = 6,
      .band_stride_bytes = 2,
  };
  const cugeo_raster_native_raster_v1 second_destination = {
      .abi_size = sizeof(second_destination),
      .sample_type = CUGEO_RASTER_SAMPLE_UINT16,
      .residency = CUGEO_RASTER_RESIDENCY_HOST,
      .data = second_output,
      .extent_bytes = sizeof(second_output),
      .width = 3,
      .height = 2,
      .bands = 3,
      .row_stride_bytes = 8,
      .pixel_stride_bytes = 2,
      .band_stride_bytes = 18,
  };
  const cugeo_raster_read_policy_v1 read_policy = {
      .abi_size = sizeof(read_policy),
      .backend = CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF,
      .allow_sub_batches = 1,
      .max_workers = 1,
      .memory_budget_bytes = CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES,
  };
  cugeo_raster_read_request_spec_v1 specifications[2] = {{0}};
  specifications[0] = (cugeo_raster_read_request_spec_v1){
      .abi_size = sizeof(specifications[0]),
      .request_id = 41,
      .image_index = 0,
      .window = first_window,
      .destination_sample_type = CUGEO_RASTER_SAMPLE_UINT16,
      .destination_residency = CUGEO_RASTER_RESIDENCY_HOST,
      .destination_width = 3,
      .destination_height = 2,
      .destination_bands = 3,
      .destination_row_stride_bytes = 20,
      .destination_pixel_stride_bytes = 6,
      .destination_band_stride_bytes = 2,
      .minimum_extent_bytes = 38,
  };
  specifications[1] = (cugeo_raster_read_request_spec_v1){
      .abi_size = sizeof(specifications[1]),
      .request_id = 7,
      .image_index = 0,
      .window = second_window,
      .destination_sample_type = CUGEO_RASTER_SAMPLE_UINT16,
      .destination_residency = CUGEO_RASTER_RESIDENCY_HOST,
      .destination_width = 3,
      .destination_height = 2,
      .destination_bands = 3,
      .destination_row_stride_bytes = 8,
      .destination_pixel_stride_bytes = 2,
      .destination_band_stride_bytes = 18,
      .minimum_extent_bytes = 50,
  };
  CHECK_CALL(cugeo_raster_dataset_plan_reads_v1(
      dataset, specifications, 2, &read_policy, &batch_plan, &error));
  CHECK(batch_plan != NULL);

  const cugeo_raster_read_request_v1 requests[2] = {
      {
          .abi_size = sizeof(cugeo_raster_read_request_v1),
          .request_id = 41,
          .image_index = 0,
          .window = first_window,
          .destination = first_destination,
      },
      {
          .abi_size = sizeof(cugeo_raster_read_request_v1),
          .request_id = 7,
          .image_index = 0,
          .window = second_window,
          .destination = second_destination,
      },
  };
  cugeo_raster_read_result_v1 results[3] = {
      {.abi_size = sizeof(cugeo_raster_read_result_v1)},
      {.abi_size = sizeof(cugeo_raster_read_result_v1)},
      {.abi_size = sizeof(cugeo_raster_read_result_v1),
       .request_id = UINT64_MAX,
       .status = UINT32_MAX},
  };
  const cugeo_raster_read_result_v1 untouched_result = results[2];
  cugeo_raster_read_batch_receipt_v1 receipt = {.abi_size = sizeof(receipt)};
  CHECK_CALL(cugeo_raster_dataset_read_many_v1(dataset, batch_plan, requests, 2,
                                            results, 3, NULL, &receipt,
                                            &error));
  CHECK(receipt.completion == CUGEO_RASTER_READ_BATCH_COMPLETE);
  CHECK(receipt.request_count == 2 && receipt.completed_requests == 2);
  CHECK(receipt.completed_prefix == 2);
  CHECK(receipt.actual_backend == CUGEO_RASTER_IO_BACKEND_NATIVE_TIFF);
  CHECK(receipt.output_bytes == 72);
  CHECK(results[0].request_id == 41 && results[1].request_id == 7);
  CHECK(results[0].status == CUGEO_RASTER_READ_COMPLETED);
  CHECK(results[1].status == CUGEO_RASTER_READ_COMPLETED);
  CHECK(results[0].output_bytes == 36 && results[1].output_bytes == 36);
  CHECK(memcmp(&results[2], &untouched_result, sizeof(untouched_result)) == 0);
  CHECK(padded_bip_matches(first_output, 10, expected_first));
  CHECK(padded_bsq_matches(second_output, expected_second));
  CHECK(indices_equal(first_output, first_padding,
                      sizeof(first_padding) / sizeof(first_padding[0]),
                      padding));
  CHECK(indices_equal(second_output, second_padding,
                      sizeof(second_padding) / sizeof(second_padding[0]),
                      padding));

  const cugeo_raster_warp_options warp_options = {
      .abi_size = sizeof(warp_options),
      .source_width = 3,
      .source_height = 2,
      .destination_width = 3,
      .destination_height = 2,
      .bands = 3,
      .dtype = CUGEO_RASTER_UINT16,
      .interpolation = CUGEO_RASTER_NEAREST,
      .destination_to_source = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
      .output_fill = 0.0,
      .nodata_policy = CUGEO_RASTER_NODATA_ANY_BAND,
      .invalid_output_policy = CUGEO_RASTER_INVALID_OUTPUT_FILL,
  };
  CHECK_CALL(cugeo_raster_plan_create(&warp_options, &warp_plan, &error));
  CHECK(warp_plan != NULL);
  const cugeo_raster_warp_io warp_io = {
      .abi_size = sizeof(warp_io),
      .source = {
          .abi_size = sizeof(cugeo_raster_raster),
          .dtype = CUGEO_RASTER_UINT16,
          .data = first_output,
          .extent_bytes = sizeof(first_output),
          .width = 3,
          .height = 2,
          .bands = 3,
          .row_stride_bytes = 20,
          .pixel_stride_bytes = 6,
          .band_stride_bytes = 2,
      },
      .destination = {
          .abi_size = sizeof(cugeo_raster_raster),
          .dtype = CUGEO_RASTER_UINT16,
          .data = warped_output,
          .extent_bytes = sizeof(warped_output),
          .width = 3,
          .height = 2,
          .bands = 3,
          .row_stride_bytes = 24,
          .pixel_stride_bytes = 6,
          .band_stride_bytes = 2,
      },
      .status = warp_status,
      .status_bytes = sizeof(warp_status),
  };
  CHECK_CALL(cugeo_raster_warp_host(warp_plan, &warp_io, &error));
  CHECK(padded_bip_matches(warped_output, 12, expected_first));
  CHECK(indices_equal(warped_output, warped_padding,
                      sizeof(warped_padding) / sizeof(warped_padding[0]),
                      padding));
  for (size_t index = 0; index < 6; ++index) {
    CHECK(warp_status[index] == CUGEO_RASTER_PIXEL_VALID);
  }
  CHECK(warp_status[6] == status_padding && warp_status[7] == status_padding);

  exit_code = 0;

cleanup:
  cugeo_raster_plan_release(warp_plan);
  warp_plan = NULL;
  cugeo_raster_plan_release(warp_plan); /* null-safe */
  cugeo_raster_read_batch_plan_release_v1(batch_plan);
  batch_plan = NULL;
  cugeo_raster_read_batch_plan_release_v1(batch_plan); /* null-safe */
  cugeo_raster_dataset_release_v1(dataset);
  dataset = NULL;
  cugeo_raster_dataset_release_v1(dataset); /* null-safe */
  if (exit_code == 0) {
    puts("strict C11 typed read-many and host warp passed");
  }
  return exit_code;
}
