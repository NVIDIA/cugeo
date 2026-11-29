/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef CUGEO_RASTER_EXAMPLE_ANALYTIC_H
#define CUGEO_RASTER_EXAMPLE_ANALYTIC_H
#include <cugeo/raster/example.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint16_t literal_source[] = {1, 101, 2, 102, 3, 103,
                                          4, 104, 5, 105, 6, 106};
typedef struct analytic_case {
  uint16_t source[14], scratch[22], destination[22];
  uint8_t status[8];
  cugeo_raster_raster src, tmp, dst;
} analytic_case;

static cugeo_raster_raster descriptor(void *data, size_t extent, int bip) {
  cugeo_raster_raster value;
  memset(&value, 0, sizeof(value));
  value.abi_size = sizeof(value);
  value.dtype = CUGEO_RASTER_UINT16;
  value.data = data;
  value.extent_bytes = extent;
  value.width = 3;
  value.height = 2;
  value.bands = 2;
  value.row_stride_bytes = bip ? 12 : 8;
  value.pixel_stride_bytes = bip ? 4 : 2;
  value.band_stride_bytes = bip ? 2 : 20;
  return value;
}

static void initialize(analytic_case *value) {
  for (size_t i = 0; i < 14; ++i)
    value->source[i] = UINT16_C(0xdead);
  memcpy(value->source + 1, literal_source, sizeof(literal_source));
  for (size_t i = 0; i < 22; ++i)
    value->scratch[i] = value->destination[i] = UINT16_C(0xdead);
  memset(value->status, 0xa5, sizeof(value->status));
  value->src = descriptor(value->source + 1, sizeof(literal_source), 1);
  value->tmp = descriptor(value->scratch + 1, sizeof(value->scratch) - 2, 0);
  value->dst =
      descriptor(value->destination + 1, sizeof(value->destination) - 2, 0);
}

static size_t compare_case(const analytic_case *value) {
  uint16_t scratch[22], destination[22], source[14];
  uint8_t status[8];
  for (size_t i = 0; i < 22; ++i)
    scratch[i] = destination[i] = UINT16_C(0xdead);
  for (size_t i = 0; i < 14; ++i)
    source[i] = UINT16_C(0xdead);
  memcpy(source + 1, literal_source, sizeof(literal_source));
  memset(status, 0xa5, sizeof(status));
  for (size_t row = 0; row < 2; ++row)
    for (size_t column = 0; column < 3; ++column) {
      status[1 + row * 3 + column] = column + 1 < 3 ? 0 : 1;
      for (size_t band = 0; band < 2; ++band) {
        const size_t physical = 1 + band * 10 + row * 4 + column;
        scratch[physical] = literal_source[(row * 3 + column) * 2 + band];
        destination[physical] =
            column + 1 < 3 ? literal_source[(row * 3 + column + 1) * 2 + band]
                           : 0;
      }
    }
#ifdef EXAMPLE_CORRUPT_EXPECTED
  destination[1] += 1;
#endif
  size_t compared = 0;
#define COMPARE(member)                                                        \
  do {                                                                         \
    for (size_t i = 0; i < sizeof(member) / sizeof(member[0]); ++i) {          \
      if (value->member[i] != member[i]) {                                     \
        fprintf(stderr, "analytic mismatch: " #member "[%zu]\n", i);           \
        return 0;                                                              \
      }                                                                        \
      ++compared;                                                              \
    }                                                                          \
  } while (0)
  COMPARE(source);
  COMPARE(scratch);
  COMPARE(destination);
  COMPARE(status);
#undef COMPARE
  return compared;
}

static int write_report(const char *path, const char *language,
                        size_t comparisons) {
  if (!comparisons)
    return 1;
  FILE *file = fopen(path, "w");
  if (!file)
    return 1;
  const int written =
      fprintf(file, "{\"language\":\"%s\",\"comparisons\":%zu}\n", language,
              comparisons);
  return fclose(file) != 0 || written <= 0;
}
#endif
