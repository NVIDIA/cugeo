/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */

#include <cugeo/raster/raster.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expression) do { if (!(expression)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression); return 1; } } while (0)
#define OMITTED(expression) do { CHECK((expression) == CUGEO_RASTER_UNSUPPORTED); CHECK(error.code == CUGEO_RASTER_UNSUPPORTED); puts(#expression); } while (0)
#define FOREIGN(type) ((type *)(uintptr_t)4096)

int main(void) {
  cugeo_raster_error error = {0};
  error.abi_size = sizeof(error);
  size_t count = 0;
  char text[256] = {0};
  cugeo_raster_raster rasters[10] = {{0}};
  cugeo_raster_native_raster_v1 natives[6] = {{0}};
  cugeo_raster_surface_geometry_coordinate coordinates[6] = {{0}};
  for (size_t i = 0; i < 10; ++i) rasters[i].abi_size = sizeof(rasters[i]);
  for (size_t i = 0; i < 6; ++i) {
    natives[i].abi_size = sizeof(natives[i]);
    coordinates[i].abi_size = sizeof(coordinates[i]);
  }
  double parameters[6] = {1, 1, 1, 1, 1, 1};
  uint64_t counters[4] = {0}; double statistics[5] = {0};
  float lattice[43008] = {0}; uint8_t bytes[4] = {0};
  OMITTED(cugeo_raster_toa_to_surface_cuda(rasters, rasters+1, rasters+2, rasters+3, rasters+4, 3, &error));
  OMITTED(cugeo_raster_sen2cor_lut_decode(bytes, sizeof(bytes), 1, 10, lattice, 43008, &error));
  OMITTED(cugeo_raster_sen2cor_lut_upload(bytes, sizeof(bytes), 1, 10, rasters, 3, &error));
  OMITTED(cugeo_raster_sen2cor_lut_sample_cuda(rasters, rasters, rasters, 3, &error));
  OMITTED(cugeo_raster_radiative_terms_normalize_cuda(rasters, rasters, 1, 3, &error));
  OMITTED(cugeo_raster_encode_l2a_cuda(rasters, rasters, 10000, 0, 3, &error));
  count = 99; OMITTED(cugeo_raster_ddv_workspace_bytes(1, 1, 10, &count, &error)); CHECK(count == 0);
  OMITTED(cugeo_raster_ddv_retrieve_cuda(rasters, rasters, rasters, parameters, counters, statistics, 3, &error));
  OMITTED(cugeo_raster_l1b_to_reflectance_cuda(rasters, rasters, parameters, 3, &error));
  OMITTED(cugeo_raster_quality_validity_cuda(rasters, rasters, 3, &error));
  OMITTED(cugeo_raster_terrain_illumination_cuda(rasters, rasters, parameters, 0, 3, &error));
  count = 99; OMITTED(cugeo_raster_surface_correction_workspace_bytes(1, 1, &count, &error)); CHECK(count == 0);
  OMITTED(cugeo_raster_surface_correction_cuda(rasters, rasters, parameters, 1, 0, 3, &error));
  OMITTED(cugeo_raster_terrain_coefficients_cuda(rasters, rasters, parameters, 3, &error));

  cugeo_raster_surface_geometry_options options = {0}; options.abi_size = sizeof(options);
  cugeo_raster_surface_geometry_plan *plan = FOREIGN(cugeo_raster_surface_geometry_plan);
  OMITTED(cugeo_raster_surface_geometry_plan_create(NULL, &options, &plan, &error)); CHECK(plan == NULL);
  plan = FOREIGN(cugeo_raster_surface_geometry_plan);
  cugeo_raster_surface_geometry_info geometry = {0}; geometry.abi_size = sizeof(geometry);
  OMITTED(cugeo_raster_surface_geometry_plan_info(plan, &geometry, &error)); CHECK(geometry.resource_count == 0);
  count = 99; text[0] = 'x';
  OMITTED(cugeo_raster_surface_geometry_resource_path(plan, 0, text, sizeof(text), &count, &error)); CHECK(count == 0 && text[0] == 0);
  count = 99; OMITTED(cugeo_raster_surface_geometry_workspace_bytes(1, 1, &count, &error)); CHECK(count == 0);
  count = 99; OMITTED(cugeo_raster_surface_geometry_illumination_workspace_bytes(1, 1, &count, &error)); CHECK(count == 0);
  cugeo_raster_surface_geometry_prepared *prepared = FOREIGN(cugeo_raster_surface_geometry_prepared);
  OMITTED(cugeo_raster_surface_geometry_prepare_cuda(plan, 1, 1, 3, &prepared, &error)); CHECK(prepared == NULL);
  prepared = FOREIGN(cugeo_raster_surface_geometry_prepared);
  OMITTED(cugeo_raster_surface_geometry_compose_cuda(rasters, rasters, 1, NULL, 0, 0, 3, &error));
  OMITTED(cugeo_raster_surface_geometry_execute_cuda(prepared, 0, 0, NULL, NULL, 0, rasters, rasters, 1, 3, &error));
  OMITTED(cugeo_raster_surface_geometry_sample_illumination_cuda(prepared, 0, 0, coordinates, parameters, rasters, rasters, 3, &error));
  count = 99; OMITTED(cugeo_raster_source_illumination_workspace_bytes(1, 1, &count, &error)); CHECK(count == 0);
  OMITTED(cugeo_raster_source_illumination_cuda(coordinates, rasters, rasters, parameters, 0, 0, 3, &error));
  cugeo_raster_surface_geometry_plan_release(plan); puts("cugeo_raster_surface_geometry_plan_release");
  cugeo_raster_surface_geometry_prepared_release(prepared); puts("cugeo_raster_surface_geometry_prepared_release");

  const char *names[1] = {"height"}; const size_t lengths[1] = {2}; double nodes[2] = {0, 1};
  cugeo_raster_atmospheric_lut *lut = FOREIGN(cugeo_raster_atmospheric_lut);
  OMITTED(cugeo_raster_atmospheric_lut_create(1, "explicit", 1, names, lengths, nodes, 2, natives, &lut, &error)); CHECK(lut == NULL);
  lut = FOREIGN(cugeo_raster_atmospheric_lut);
  count = 99; OMITTED(cugeo_raster_atmospheric_lut_staging_bytes(lut, &count, &error)); CHECK(count == 0);
  cugeo_raster_atmospheric_lut_prepared *device_lut = FOREIGN(cugeo_raster_atmospheric_lut_prepared);
  OMITTED(cugeo_raster_atmospheric_lut_prepare_cuda(lut, 1, 3, &device_lut, &error)); CHECK(device_lut == NULL);
  device_lut = FOREIGN(cugeo_raster_atmospheric_lut_prepared);
  OMITTED(cugeo_raster_atmospheric_lut_sample_cuda(device_lut, natives, 1, natives, 3, &error));
  OMITTED(cugeo_raster_toa_to_surface_native_cuda(natives, rasters, 3, &error));
  OMITTED(cugeo_raster_atmospheric_lut_prepare_device_cuda(1, "explicit", 1, names, lengths, nodes, 2, natives, 1, 3, &device_lut, &error)); CHECK(device_lut == NULL);
  device_lut = FOREIGN(cugeo_raster_atmospheric_lut_prepared);
  count = 99; OMITTED(cugeo_raster_atmospheric_lut_prepared_staging_bytes(device_lut, &count, &error)); CHECK(count == 0);
  cugeo_raster_atmospheric_lut_release(lut); puts("cugeo_raster_atmospheric_lut_release");
  cugeo_raster_atmospheric_lut_prepared_release(device_lut); puts("cugeo_raster_atmospheric_lut_prepared_release");

  cugeo_raster_surface_field_sampler *sampler = FOREIGN(cugeo_raster_surface_field_sampler);
  OMITTED(cugeo_raster_surface_field_sampler_create(parameters, 32619, 1, 1, 1, 1, &sampler, &error)); CHECK(sampler == NULL);
  count = 99; OMITTED(cugeo_raster_surface_field_sampler_workspace_bytes(1, 1, &count, &error)); CHECK(count == 0);
  sampler = FOREIGN(cugeo_raster_surface_field_sampler);
  OMITTED(cugeo_raster_surface_field_sampler_sample_cuda(sampler, coordinates, parameters, 0, 0, rasters, rasters, rasters, 3, &error));
  cugeo_raster_surface_field_sampler_release(sampler); puts("cugeo_raster_surface_field_sampler_release");

  CHECK(cugeo_raster_surface_correction_workspace_bytes(1, 1, NULL, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  rasters[0].abi_size = 0;
  CHECK(cugeo_raster_surface_geometry_compose_cuda(rasters, rasters, 1, NULL, 0, 0, 3, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(cugeo_raster_quality_validity_cuda(rasters, rasters, 3, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(cugeo_raster_surface_geometry_plan_create(NULL, NULL, &plan, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  _Alignas(max_align_t) unsigned char unaligned[2 * sizeof(size_t)] = {0};
  CHECK(cugeo_raster_surface_correction_workspace_bytes(1, 1, (size_t *)(void *)(unaligned + 1), &error) == CUGEO_RASTER_BUFFER_ERROR);
  cugeo_raster_error saved_error = error;
  CHECK(cugeo_raster_surface_geometry_plan_info((cugeo_raster_surface_geometry_plan *)(void *)&error, &geometry, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(&error, &saved_error, sizeof(error)) == 0);
  CHECK(cugeo_raster_atmospheric_lut_staging_bytes((cugeo_raster_atmospheric_lut *)(void *)&error, &count, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(memcmp(&error, &saved_error, sizeof(error)) == 0);
  CHECK(cugeo_raster_surface_geometry_plan_create(NULL, &options, (cugeo_raster_surface_geometry_plan **)(void *)&options, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(options.abi_size == sizeof(options));
  CHECK(cugeo_raster_surface_field_sampler_create(parameters, 32619, 1, 1, 1, 1, (cugeo_raster_surface_field_sampler **)(void *)parameters, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(parameters[0] == 1);
  CHECK(cugeo_raster_surface_field_sampler_create(parameters, 32619, 1, 1, 1, 0, &sampler, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(cugeo_raster_atmospheric_lut_create(1, "explicit", 1, names, lengths, nodes, 2, natives, (cugeo_raster_atmospheric_lut **)(void *)nodes, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(nodes[0] == 0 && nodes[1] == 1);
  CHECK(cugeo_raster_atmospheric_lut_prepare_device_cuda(1, "explicit", 1, names, lengths, nodes, 2, natives, 1, 3, (cugeo_raster_atmospheric_lut_prepared **)(void *)nodes, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(nodes[0] == 0 && nodes[1] == 1);
  rasters[0].abi_size = sizeof(rasters[0]);
  for (uintptr_t stream = 0; stream <= 2; ++stream) {
    CHECK(cugeo_raster_quality_validity_cuda(rasters, rasters, stream, &error) == CUGEO_RASTER_UNSUPPORTED);
  }
  natives[0].flags = 1;
  CHECK(cugeo_raster_atmospheric_lut_create(1, "explicit", 1, names, lengths, nodes, 2, natives, &lut, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  CHECK(cugeo_raster_atmospheric_lut_prepare_device_cuda(1, "explicit", 1, names, lengths, nodes, 2, natives, 1, 3, &device_lut, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  return 0;
}
