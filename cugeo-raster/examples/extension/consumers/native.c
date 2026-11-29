/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */
#include "analytic.h"

static int invalid_inputs(void) {
  enum {
    BAD_SOURCE_HEADER,
    BAD_SCRATCH_HEADER,
    BAD_DESTINATION_HEADER,
    EMPTY_SHAPE,
    DIFFERENT_SHAPE,
    SHORT_SOURCE,
    SHORT_SCRATCH,
    SHORT_DESTINATION,
    SHORT_STATUS,
    NULL_STATUS,
    UNKNOWN_DTYPE,
    NON_UINT16,
    NULL_SOURCE_RECORD,
    NULL_SCRATCH_RECORD,
    NULL_DESTINATION_RECORD,
    CONTROL_COUNT
  };
  for (unsigned control = 0; control < CONTROL_COUNT; ++control) {
    analytic_case value;
    initialize(&value);
    cugeo_raster_error error = {0};
    error.abi_size = sizeof(error);
    const cugeo_raster_raster *src = &value.src, *tmp = &value.tmp,
                              *dst = &value.dst;
    uint8_t *status = value.status + 1;
    size_t capacity = 6;
    cugeo_raster_error_code expected = CUGEO_RASTER_INVALID_ARGUMENT;
    switch (control) {
    case BAD_SOURCE_HEADER:
      value.src.abi_size = 0;
      break;
    case BAD_SCRATCH_HEADER:
      value.tmp.abi_size = 0;
      break;
    case BAD_DESTINATION_HEADER:
      value.dst.abi_size = 0;
      break;
    case EMPTY_SHAPE:
      value.src.width = 0;
      break;
    case DIFFERENT_SHAPE:
      value.dst.bands = 1;
      break;
    case SHORT_SOURCE:
      value.src.extent_bytes = 1;
      expected = CUGEO_RASTER_BUFFER_ERROR;
      break;
    case SHORT_SCRATCH:
      value.tmp.extent_bytes = 1;
      expected = CUGEO_RASTER_BUFFER_ERROR;
      break;
    case SHORT_DESTINATION:
      value.dst.extent_bytes = 1;
      expected = CUGEO_RASTER_BUFFER_ERROR;
      break;
    case SHORT_STATUS:
      capacity = 5;
      expected = CUGEO_RASTER_BUFFER_ERROR;
      break;
    case NULL_STATUS:
      status = NULL;
      expected = CUGEO_RASTER_BUFFER_ERROR;
      break;
    case UNKNOWN_DTYPE:
      value.src.dtype = value.tmp.dtype = value.dst.dtype = UINT32_MAX;
      expected = CUGEO_RASTER_UNSUPPORTED;
      break;
    case NON_UINT16:
      value.src.dtype = value.tmp.dtype = value.dst.dtype = CUGEO_RASTER_UINT8;
      expected = CUGEO_RASTER_UNSUPPORTED;
      break;
    case NULL_SOURCE_RECORD:
      src = NULL;
      break;
    case NULL_SCRATCH_RECORD:
      tmp = NULL;
      break;
    case NULL_DESTINATION_RECORD:
      dst = NULL;
      break;
    }
    const cugeo_raster_error_code actual = cugeo_raster_example_copy_shift_host(
        src, tmp, dst, status, capacity, &error);
    if (actual != expected || error.code != (uint32_t)expected) {
      fprintf(stderr, "admission control %u: got %u expected %u\n", control,
              (unsigned)actual, (unsigned)expected);
      return 1;
    }
    for (size_t i = 0; i < 22; ++i)
      if (value.destination[i] != UINT16_C(0xdead))
        return 1;
    for (size_t i = 0; i < 8; ++i)
      if (value.status[i] != UINT8_C(0xa5))
        return 1;
  }
  return 0;
}

static int mismatched_destination(void) {
  for (unsigned axis = 0; axis < 2; ++axis) {
    analytic_case value;
    initialize(&value);
    uint16_t destination[64];
    uint8_t status[32];
    for (size_t i = 0; i < sizeof(destination) / sizeof(destination[0]); ++i)
      destination[i] = UINT16_C(0xdead);
    memset(status, 0xa5, sizeof(status));
    cugeo_raster_raster dst =
        descriptor(destination + 1, sizeof(destination) - 2, 0);
    dst.width += axis == 0;
    dst.height += axis == 1;
    dst.row_stride_bytes = (dst.width + 1) * sizeof(uint16_t);
    dst.band_stride_bytes = (dst.height + 1) * dst.row_stride_bytes;
    cugeo_raster_error error = {0};
    error.abi_size = sizeof(error);
    const cugeo_raster_error_code code = cugeo_raster_example_copy_shift_host(
        &value.src, &value.tmp, &dst, status + 1, sizeof(status) - 2, &error);
    if (code != CUGEO_RASTER_INVALID_ARGUMENT ||
        error.code != CUGEO_RASTER_INVALID_ARGUMENT) {
      fprintf(stderr, "destination %s mismatch: got %u expected1\n",
              axis == 0 ? "width" : "height", (unsigned)code);
      return 1;
    }
    for (size_t i = 0; i < sizeof(destination) / sizeof(destination[0]); ++i)
      if (destination[i] != UINT16_C(0xdead))
        return 1;
    for (size_t i = 0; i < sizeof(status); ++i)
      if (status[i] != UINT8_C(0xa5))
        return 1;
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  if (invalid_inputs() || mismatched_destination())
    return 1;
  analytic_case value;
  initialize(&value);
  cugeo_raster_error error = {0};
  error.abi_size = sizeof(error);
  if (cugeo_raster_example_copy_shift_host(&value.src, &value.tmp, &value.dst,
                                           value.status + 1, 6,
                                           &error) != CUGEO_RASTER_SUCCESS) {
    fprintf(stderr, "native composition failed: %u %s\n", error.code,
            error.message);
    return 1;
  }
  return write_report(argv[1], "c", compare_case(&value));
}
