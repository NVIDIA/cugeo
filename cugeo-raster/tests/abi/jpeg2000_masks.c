// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Merge tier; dataset-mask-contract.md native source facts and typed errors. */
#include <cugeo/raster/raster.h>
#include <assert.h>
#ifdef __cplusplus
#include <cugeo/raster/jpeg2000.hpp>
#endif

int main(void) {
  const char *paths[] = {
      "tests/data/jpeg2000_masks/allvalid_u8.jp2",
      "tests/data/jpeg2000_masks/color_cdef.jp2",
      "tests/data/jpeg2000_masks/raw_u8.j2k",
      "tests/data/jpeg2000_masks/native_nodata.jp2",
      "tests/data/jpeg2000_masks/external.jp2",
      "tests/data/jpeg2000_masks/pam.jp2"};
  cugeo_raster_error error = {0};
  error.abi_size = sizeof(error);
  for (size_t index = 0; index < sizeof(paths) / sizeof(paths[0]); ++index) {
    cugeo_raster_jpeg2000_source *source = NULL;
    assert(cugeo_raster_jpeg2000_source_open_v1(paths[index], &source, &error) == 0);
    cugeo_raster_mask_source facts = {0};
    facts.abi_size = sizeof(facts);
    if (index < 4) {
      assert(cugeo_raster_jpeg2000_mask_source(source, 0, &facts, &error) == 0);
      assert(facts.kind == (index == 3 ? CUGEO_RASTER_MASK_NODATA : CUGEO_RASTER_MASK_ALL_VALID));
      assert(facts.mask_flags == (index == 3 ? 8U : 1U));
      assert(facts.has_nodata == (index == 3 ? 1U : 0U));
      assert(facts.nodata == 0.0);
      assert(cugeo_raster_jpeg2000_mask_source(source, UINT64_MAX, &facts, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
      cugeo_raster_read_geometry_request geometry = {0};
      geometry.abi_size = sizeof(geometry);
      geometry.image_width = 32;
      geometry.image_height = 16;
      geometry.window[2] = 32.0;
      geometry.window[3] = 16.0;
      cugeo_raster_mask_sample_spec spec = {0};
      spec.abi_size = sizeof(spec);
      if (index == 0) {
        assert(cugeo_raster_jpeg2000_coverage_sample_spec(
            source, &geometry, CUGEO_RASTER_NEAREST, 0, &spec, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
        assert(cugeo_raster_jpeg2000_coverage_sample_spec(
            source, &geometry, CUGEO_RASTER_BILINEAR, 0, &spec, &error) == CUGEO_RASTER_UNSUPPORTED);
        assert(cugeo_raster_jpeg2000_mask_sample_spec(
            source, &geometry, CUGEO_RASTER_NEAREST, 0, 0, &spec, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
        assert(cugeo_raster_jpeg2000_mask_sample_spec(
            source, &geometry, CUGEO_RASTER_BILINEAR, 0, 0, &spec, &error) == CUGEO_RASTER_UNSUPPORTED);
        geometry.has_fill_value = 1;
        geometry.fill_value = 9;
        assert(cugeo_raster_jpeg2000_mask_sample_spec(
            source, &geometry, CUGEO_RASTER_NEAREST, 0, 0, &spec, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
        geometry.has_fill_value = 0;
        geometry.image_width = 31;
        assert(cugeo_raster_jpeg2000_mask_sample_spec(
            source, &geometry, CUGEO_RASTER_NEAREST, 0, 0, &spec, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
        geometry.image_width = 32;
        cugeo_raster_native_raster_v1 destination = {0};
        destination.abi_size = sizeof(destination);
        destination.residency = CUGEO_RASTER_RESIDENCY_CUDA_DEVICE;
        destination.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
        destination.data = (void *)(uintptr_t)1;
        destination.extent_bytes = 512;
        destination.width = 32;
        destination.height = 16;
        destination.bands = 1;
        destination.row_stride_bytes = 32;
        destination.pixel_stride_bytes = 1;
        destination.band_stride_bytes = 1;
        cugeo_raster_mask_cuda_options options = {0};
        options.abi_size = sizeof(options);
        options.context = 1;
        options.memory_budget_bytes = 512;
        options.retained_device_bytes = 512;
        assert(cugeo_raster_jpeg2000_masks_cuda_admit(source, &geometry, 1, 0, 1,
            &destination, &options, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
        assert(cugeo_raster_jpeg2000_masks_cuda_admit(source, &geometry, 2, 0, 1,
            &destination, &options, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
        assert(cugeo_raster_jpeg2000_masks_cuda_admit(source, &geometry, 1, 2, 1,
            &destination, &options, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
        assert(cugeo_raster_jpeg2000_masks_cuda_admit(source, &geometry, 2, 1, 1,
            &destination, &options, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
        options.memory_budget_bytes = 511;
        assert(cugeo_raster_jpeg2000_masks_cuda_admit(source, &geometry, 1, 0, 1,
            &destination, &options, &error) == CUGEO_RASTER_RESOURCE_LIMIT);
        spec.flags = 1;
        assert(cugeo_raster_jpeg2000_mask_sample_spec(
            source, &geometry, CUGEO_RASTER_NEAREST, 0, 0, &spec, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
      }
      facts.flags = 1;
      assert(cugeo_raster_jpeg2000_mask_source(source, 0, &facts, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
      facts.flags = 0;
      facts.reserved0 = 1;
      assert(cugeo_raster_jpeg2000_mask_source(source, 0, &facts, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
      facts.reserved0 = 0;
      facts.abi_size = 0;
      assert(cugeo_raster_jpeg2000_mask_source(source, 0, &facts, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
#ifdef __cplusplus
      auto owner = cugeo::raster::io::jpeg2000::source::open(paths[index]);
      assert(owner.mask_source(0).mask_flags == (index == 3 ? 8U : 1U));
#endif
    } else {
      assert(cugeo_raster_jpeg2000_mask_source(source, 0, &facts, &error) == CUGEO_RASTER_UNSUPPORTED);
    }
    assert(cugeo_raster_jpeg2000_source_close_v1(&source, &error) == 0);
  }
  cugeo_raster_mask_source facts = {0};
  facts.abi_size = sizeof(facts);
  assert(cugeo_raster_jpeg2000_mask_source(NULL, 0, &facts, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(cugeo_raster_jpeg2000_mask_source(NULL, 0, NULL, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  return 0;
}
