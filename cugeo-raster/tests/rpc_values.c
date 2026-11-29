// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Merge-tier native/installed query buffers for sensor_model_rpc_values. */
#include <cugeo/raster/raster.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>

static cugeo_raster_rpc_model_v1 descriptor(void) {
  cugeo_raster_rpc_model_v1 value = {0};
  value.abi_size = sizeof(value);
  for (size_t i = 7; i < 12; ++i) value.values[i] = 1.;
  value.values[14] = value.values[32] = value.values[53] = value.values[72] = 1.;
  return value;
}

static void queries(const double *correction) {
  const struct {
    size_t capacity;
    int null_buffer;
    cugeo_raster_error_code code;
  } cases[] = {
      {0, 1, CUGEO_RASTER_SUCCESS},
      {92, 1, CUGEO_RASTER_INVALID_ARGUMENT},
      {0, 0, CUGEO_RASTER_BUFFER_ERROR},
      {91, 0, CUGEO_RASTER_BUFFER_ERROR},
      {92, 0, CUGEO_RASTER_SUCCESS},
      {93, 0, CUGEO_RASTER_SUCCESS},
  };
  const cugeo_raster_rpc_model_v1 input = descriptor();
  cugeo_raster_sensor_model *model = NULL;
  cugeo_raster_error error = {0};
  error.abi_size = sizeof(error);
  assert(cugeo_raster_sensor_model_create_rpc(&input, correction, &model, &error) == CUGEO_RASTER_SUCCESS);
  assert(model != NULL);
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    double output[93], before[93];
    for (size_t j = 0; j < sizeof(output) / sizeof(output[0]); ++j) output[j] = 123.;
    memcpy(before, output, sizeof(output));
    size_t required = 777;
    const cugeo_raster_error_code expected = correction ? CUGEO_RASTER_UNSUPPORTED : cases[i].code;
    const cugeo_raster_error_code code = cugeo_raster_sensor_model_rpc_values(
        model, cases[i].null_buffer ? NULL : output, cases[i].capacity, &required, &error);
    fprintf(stderr, "RPC export correction=%d null=%d capacity=%zu code=%u expected=%u required=%zu\n",
            correction != NULL, cases[i].null_buffer, cases[i].capacity, (unsigned)code, (unsigned)expected, required);
    assert(code == expected);
    assert(error.code == expected);
    assert(required == (correction ? 0 : 92));
    if (!correction && !cases[i].null_buffer && expected == CUGEO_RASTER_SUCCESS) {
      assert(memcmp(output, input.values, sizeof(input.values)) == 0);
      assert(output[92] == before[92]);
    } else {
      assert(memcmp(output, before, sizeof(output)) == 0);
    }
  }
  double output = 123.;
  const cugeo_raster_error_code code = cugeo_raster_sensor_model_rpc_values(model, &output, 1, NULL, &error);
  assert(code == (correction ? CUGEO_RASTER_UNSUPPORTED : CUGEO_RASTER_INVALID_ARGUMENT));
  assert(output == 123.);
  cugeo_raster_sensor_model_release(model);
}

int main(void) {
  queries(NULL);
  const double correction[] = {.25, 1., 0., -.5, 0., 1.};
  queries(correction);
  puts("RPC export query/copy and corrected refusal passed");
  return 0;
}
