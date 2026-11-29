// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge tier for coordinates/statuses; Float32 height cells are on demand.
#pragma once

struct RetainedCase { double x, y, longitude, latitude; unsigned status; };
#include "fixtures/utm_retained.cuh"
struct RetainedResult { double longitude[2], latitude[2]; std::uint8_t status[2]; };
#if defined(__x86_64__)
static constexpr const char* retained_host_platform = "x86_64";
#elif defined(__aarch64__)
static constexpr const char* retained_host_platform = "aarch64";
#else
static constexpr const char* retained_host_platform = "unknown";
#endif

static bool retained_quiet_nan(double value) {
  std::uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return std::isnan(value) && (bits & UINT64_C(0x0008000000000000));
}

__global__ void retained_rows(const RetainedCase* input, RetainedResult* output,
                              std::size_t count, cugeo_proj_device_utm_descriptor descriptor) {
  const auto i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= count) return;
  d::wgs84_zone_parameters fixed{descriptor.zone, descriptor.south != 0, descriptor.arithmetic_profile};
  d::descriptor_parameters prepared{descriptor};
  const auto c = input[i];
  auto& r = output[i];
  r.status[0] = d::transform_row(c.x, c.y, fixed, descriptor.direction,
                               &r.longitude[0], &r.latitude[0]);
  r.status[1] = d::transform_row(c.x, c.y, prepared, descriptor.direction,
                               &r.longitude[1], &r.latitude[1]);
}

static void run_retained(bool emit) {
  const auto count = sizeof(retained_cases)/sizeof(retained_cases[0]);
  if (!count) throw std::runtime_error("empty retained operation corpus");
  cugeo_proj_plan* plan = nullptr;
  cugeo_proj_error error{sizeof(error), 0, {}};
  cugeo_proj_plan_options options{sizeof(options), 32613, 4326, 2, 1, 0, 0, 0};
  cugeo_proj_device_utm_descriptor descriptor{};
  descriptor.abi_size = sizeof(descriptor);
  descriptor.api_version = CUGEO_PROJ_DEVICE_UTM_API_VERSION;
  if (cugeo_proj_plan_create(&options, 0, 0, nullptr,  &plan, &error) != CUGEO_PROJ_SUCCESS ||
      cugeo_proj_experimental_device_utm_export(plan, &descriptor, &error) != CUGEO_PROJ_SUCCESS)
    throw std::runtime_error(error.message);
  RetainedCase* input;
  RetainedResult* output;
  std::vector<RetainedResult> results(count);
  check(cudaMalloc(&input, sizeof(retained_cases)));
  check(cudaMalloc(&output, count*sizeof(RetainedResult)));
  check(cudaMemcpy(input, retained_cases, sizeof(retained_cases), cudaMemcpyHostToDevice));
  retained_rows<<<(count + 127)/128, 128>>>(input, output, count, descriptor);
  check(cudaGetLastError());
  check(cudaMemcpy(results.data(), output, count*sizeof(RetainedResult), cudaMemcpyDeviceToHost));
  check(cudaFree(output));
  check(cudaFree(input));
  cugeo_proj_plan_release(plan);
  if (emit) std::printf("UTM_RETAINED %s %s %u %zu\n", retained_fixture_sha256,
                         proj_info().version, descriptor.arithmetic_profile, count);
  geod_geodesic geodesic;
  geod_init(&geodesic, 6378137., 1. / 298.257223563);
  PJ_CONTEXT* context = proj_context_create();
  if (!context) throw std::runtime_error("PROJ context unavailable");
  proj_log_level(context, PJ_LOG_NONE);
  PJ* raw = proj_create_crs_to_crs(context, "EPSG:32613", "EPSG:4326", nullptr);
  PJ* oracle = raw ? proj_normalize_for_visualization(context, raw) : nullptr;
  proj_destroy(raw);
  if (!oracle) throw std::runtime_error("retained runtime PROJ operation unavailable");
  // PROJ 9.4.0 reproduces the capture bit for bit on the capture's platform;
  // elsewhere the host libm rounds differently, so the capture and the runtime
  // agree within the one-micrometre contract.
  const bool captured = std::string(proj_info().version) == "9.4.0";
  const bool pinned = captured && std::string(retained_capture_platform) == retained_host_platform;
  std::size_t successful = 0, rejected = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto c = retained_cases[i];
    proj_errno_reset(oracle);
    const auto expected = proj_trans(oracle, PJ_FWD, proj_coord(c.x, c.y, 0, 0));
    const bool ok = proj_errno(oracle) == 0 && std::isfinite(expected.xy.x) &&
                    std::isfinite(expected.xy.y);
    if (ok != (c.status == CUGEO_PROJ_ROW_OK))
      throw std::runtime_error("retained runtime PROJ acceptance changed");
    if (ok && pinned &&
        (!primitive_equal(c.longitude, expected.xy.x) ||
         !primitive_equal(c.latitude, expected.xy.y)))
      throw std::runtime_error("retained pinned PROJ coordinates changed");
    if (ok && captured && !pinned) {
      double metres;
      geod_inverse(&geodesic, expected.xy.y, expected.xy.x, c.latitude, c.longitude,
                   &metres, nullptr, nullptr);
      if (!std::isfinite(metres) || metres > 1e-6)
        throw std::runtime_error("retained PROJ coordinates differ from the capture by over one micrometre");
    }
    for (unsigned mode = 0; mode < 2; ++mode) {
      const auto& r = results[i];
      if (emit) std::printf("UTM_ROW %zu %u %u %a %a\n", i, mode, r.status[mode],
                             r.longitude[mode], r.latitude[mode]);
      if (r.status[mode] != c.status)
        throw std::runtime_error("retained row status mismatch");
      if (c.status != CUGEO_PROJ_ROW_OK) {
        if (!retained_quiet_nan(r.longitude[mode]) || !retained_quiet_nan(r.latitude[mode]))
          throw std::runtime_error("retained rejected coordinates must be quiet NaNs");
        ++rejected;
        continue;
      }
      if ((expected.xy.x == 0 && !primitive_equal(expected.xy.x, r.longitude[mode])) ||
          (expected.xy.y == 0 && !primitive_equal(expected.xy.y, r.latitude[mode])))
        throw std::runtime_error("retained signed zero mismatch");
      double metres;
      geod_inverse(&geodesic, expected.xy.y, expected.xy.x, r.latitude[mode], r.longitude[mode],
                   &metres, nullptr, nullptr);
      if (!std::isfinite(metres) || metres > 1e-6)
        throw std::runtime_error("retained horizontal agreement exceeded one micrometre");
      ++successful;
    }
  }
  proj_destroy(oracle);
  proj_context_destroy(context);
  if (!successful || !rejected) throw std::runtime_error("empty retained status class");
  std::printf("RETAINED coordinates=%zu rejected=%zu providers=2\n", successful, rejected);
}
