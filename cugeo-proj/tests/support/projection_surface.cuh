// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The grouped projection profile table, the PROJ host oracle, the comparison
// with it and the runtime PROJ probe shared by the projection-surface GPU
// harnesses.
#pragma once

#include "cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cugeo_proj_test {

inline constexpr size_t kRows = 5;
inline constexpr size_t kValidityBitOffset = 3;
inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kEarthRadius = 6378137.0;
inline constexpr double kToleranceMetres = 1.0e-6;

inline constexpr const char* kWgs84 = "EPSG:4326";
inline constexpr const char* kSphere =
    "+proj=longlat +R=6371007.180918474 +type=crs";

struct Profile {
  const char* artifact;
  const char* name;
  const char* source;
  const char* target;
  std::array<double, 6> geographic;
  bool lifecycle;
};

// Each entry is an exact registered CRS pair. The first entry for each shared
// artifact also exercises zero-row enqueue, graph replay, and simultaneous
// execution with two workspaces. The complete table reaches every executable
// method/setup mode in the grouped projection launchers.
inline const Profile kProfiles[] = {
    {"conformal", "lcc-1sp-north", kWgs84,
     "+proj=lcc +lat_0=33 +lon_0=-96 +lat_1=33 +k_0=0.9999 +x_0=200000 +y_0=100000 +datum=WGS84 +units=m +type=crs",
     {-96, 33, -100, 40, -80, 50}, true},
    {"conformal", "lcc-1sp-south", kWgs84,
     "+proj=lcc +lat_0=-33 +lon_0=135 +lat_1=-33 +k_0=0.9999 +x_0=200000 +y_0=100000 +datum=WGS84 +units=m +type=crs",
     {135, -33, 125, -45, 150, -20}, false},
    {"conformal", "lcc-1sp-north-international-foot", kWgs84,
     "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 +x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs",
     {-90, 35, -100, 40, -75, 55}, false},
    {"conformal", "lcc-2sp-north", kWgs84, "EPSG:7755",
     {81.5, 21.5, 75, 15, 90, 30}, false},
    {"conformal", "lcc-2sp-south", kWgs84, "EPSG:3033",
     {95, -70, 65, -65, 140, -75}, false},
    {"conformal", "polar-stereographic-a-north", kWgs84, "EPSG:5041",
     {0, 90, 45, 80, -90, 70}, false},
    {"conformal", "polar-stereographic-a-south", kWgs84, "EPSG:5042",
     {0, -90, 45, -80, -90, -70}, false},
    {"conformal", "polar-stereographic-b-north", kWgs84, "EPSG:3413",
     {-45, 90, 0, 80, -90, 70}, false},
    {"conformal", "polar-stereographic-b-south", kWgs84, "EPSG:3031",
     {0, -90, 45, -80, -90, -70}, false},

    {"equal-area", "aea-ellipsoidal-north", kWgs84,
     "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
     {-96, 23, -110, 35, -75, 50}, true},
    {"equal-area", "aea-spherical-north", kSphere,
     "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {-96, 23, -110, 35, -75, 50}, false},
    {"equal-area", "aea-spherical-south", kSphere,
     "+proj=aea +lat_0=-23 +lon_0=96 +lat_1=-29.5 +lat_2=-45.5 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {96, -23, 80, -35, 115, -50}, false},
    {"equal-area", "aea-niwa-signed-cone", kWgs84, "EPSG:9191",
     {173, -41, 160, -30, -175, -50}, false},
    {"equal-area", "cea-ellipsoidal", kWgs84, "EPSG:6933",
     {0, 0, 45, 20.5, -100, -60}, false},
    {"equal-area", "cea-spherical", kSphere,
     "+proj=cea +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 45, 50, -100, -60}, false},
    {"equal-area", "laea-equatorial", kWgs84,
     "+proj=laea +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
     {0, 0, 30, 20, -60, -30}, false},
    {"equal-area", "laea-oblique", kWgs84,
     "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
     {10, 35, 30, 20, -60, -30}, false},
    {"equal-area", "laea-north-polar", kWgs84, "EPSG:6931",
     {0, 90, -92.19778108596802, 89.73540446321103, -90, 20}, false},
    {"equal-area", "laea-south-polar", kWgs84, "EPSG:6932",
     {0, -90, -39.500306606292725, -89.74578974900318, -90, -20}, false},

    {"azimuthal", "ortho-equatorial", kSphere,
     "+proj=ortho +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 20, 20, -30, -20}, true},
    {"azimuthal", "ortho-oblique", kSphere,
     "+proj=ortho +lat_0=25 +lon_0=-90 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {-90, 25, -75, 35, -105, 15}, false},
    {"azimuthal", "ortho-north-polar", kSphere,
     "+proj=ortho +lat_0=90 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 85, 45, 80, -60, 70}, false},
    {"azimuthal", "ortho-south-polar", kSphere,
     "+proj=ortho +lat_0=-90 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, -85, 45, -80, -60, -70}, false},
    {"azimuthal", "gnom-equatorial", kSphere,
     "+proj=gnom +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 20, 20, -30, -20}, false},
    {"azimuthal", "gnom-oblique", kSphere,
     "+proj=gnom +lat_0=25 +lon_0=-90 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {-90, 25, -75, 35, -105, 15}, false},
    {"azimuthal", "gnom-north-polar", kSphere,
     "+proj=gnom +lat_0=90 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 85, 45, 80, -60, 70}, false},
    {"azimuthal", "gnom-south-polar", kSphere,
     "+proj=gnom +lat_0=-90 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, -85, 45, -80, -60, -70}, false},
    {"azimuthal", "aeqd-equatorial", kSphere,
     "+proj=aeqd +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 20, 20, -30, -20}, false},
    {"azimuthal", "aeqd-oblique", kSphere,
     "+proj=aeqd +lat_0=25 +lon_0=-90 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {-90, 25, -75, 35, -105, 15}, false},
    {"azimuthal", "aeqd-north-polar", kSphere,
     "+proj=aeqd +lat_0=90 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 85, 45, 80, -60, 70}, false},
    {"azimuthal", "aeqd-south-polar", kSphere,
     "+proj=aeqd +lat_0=-90 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, -85, 45, -80, -60, -70}, false},

    {"sinu-robin", "sinusoidal-ellipsoidal", kWgs84,
     "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, true},
    {"sinu-robin", "sinusoidal-spherical", kSphere,
     "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},
    {"sinu-robin", "robinson", kSphere,
     "+proj=robin +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},

    {"world", "equal-earth", kWgs84, "EPSG:8857",
     {0, 0, 40, 35, -100, -60}, true},
    {"world", "mollweide", kSphere,
     "+proj=moll +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},
    {"world", "eckert-iv", kSphere,
     "+proj=eck4 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},
    {"world", "eckert-vi", kSphere,
     "+proj=eck6 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},
    {"world", "natural-earth", kSphere,
     "+proj=natearth +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},

    {"specialized", "omerc-a", kWgs84,
     "+proj=omerc +lat_0=45.309166666666663 +lonc=-86 +alpha=337.25556 +gamma=337.25556 +k=0.9996 +x_0=2546731.496 +y_0=-4354009.816 +no_uoff +datum=WGS84 +units=m +type=crs",
     {-86, 45.3, -89, 43, -83, 47}, true},
    {"specialized", "omerc-b", kWgs84,
     "+proj=omerc +lat_0=46.952405555555558 +lonc=7.439583333333333 +alpha=90 +gamma=90 +k=1 +x_0=2600000 +y_0=1200000 +datum=WGS84 +units=m +type=crs",
     {7.44, 46.95, 6.5, 46.2, 9.5, 47.5}, false},
    {"specialized", "geos-sweep-x", kWgs84,
     "+proj=geos +lon_0=0 +h=35785831 +sweep=x +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
     {0, 0, 30, 20, -40, -20}, false},
    {"specialized", "geos-sweep-y", kWgs84,
     "+proj=geos +lon_0=0 +h=35785831 +sweep=y +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
     {0, 0, 30, 20, -40, -20}, false},

    {"repair", "sterea-wgs84", kWgs84,
     "+proj=sterea +lat_0=52.156160555555552 +lon_0=5.3876388888888895 +k=0.9999079 +x_0=155000 +y_0=463000 +datum=WGS84 +units=m +type=crs",
     {5.38764, 52.15616, 4.5, 51.2, 6.8, 53.2}, true},
    {"repair", "sterea-bessel", "EPSG:4289", "EPSG:28992",
     {5.38764, 52.15616, 4.5, 51.2, 6.8, 53.2}, false},
    {"repair", "wintri-conventional", kSphere,
     "+proj=wintri +lat_1=50.4597762521898 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},
    {"repair", "wintri-lat1-zero", kSphere,
     "+proj=wintri +lat_1=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
     {0, 0, 40, 35, -100, -60}, false},
};

struct Pair {
  double x;
  double y;
  double guard;
};

struct Rows {
  std::array<double, kRows> x;
  std::array<double, kRows> y;
  uint8_t validity;
};

struct Result {
  std::array<double, kRows> x;
  std::array<double, kRows> y;
  std::array<uint8_t, kRows> status;
  uint8_t validity;
};

// "<artifact>/<name>", the failure label of a profile's cases.
inline std::string profile_label(const Profile& profile) {
  return std::string(profile.artifact) + "/" + profile.name;
}

inline cugeo_proj_plan* make_plan(const Profile& profile, bool inverse,
                               cugeo_proj_error* error) {
  cugeo_proj_crs_plan_options options{
      sizeof(cugeo_proj_crs_plan_options), inverse ? profile.target : profile.source,
      inverse ? profile.source : profile.target, 2, 1, 0, 0, 0};
  cugeo_proj_plan* plan = nullptr;
  check(cugeo_proj_plan_create_crs(&options, 0, 0, nullptr,  &plan, error), *error,
        inverse ? "create inverse plan" : "create forward plan");
  return plan;
}

struct ProfileProbe {
  const Profile* profile;
  bool supported;
};

inline std::vector<ProfileProbe>& profile_probes() {
  static std::vector<ProfileProbe> probes;
  return probes;
}

// Whether the runtime PROJ meets the profile's registered minimum. The first
// query for a profile prepares it once and prints one UNTESTED line when the
// runtime PROJ is older; later queries reuse the answer. Any other prepare
// failure fails the harness.
inline bool runtime_supports(const Profile& profile, CUcontext context) {
  for (const ProfileProbe& probe : profile_probes()) {
    if (probe.profile == &profile) return probe.supported;
  }
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan = make_plan(profile, false, &error);
  cugeo_proj_prepared* prepared = nullptr;
  const cugeo_proj_error_code result = cugeo_proj_prepare_cuda(
      plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,  &prepared, &error);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
  if (result == CUGEO_PROJ_PROJ_VERSION_REQUIRED) {
    std::printf("UNTESTED: %s/%s: %s\n", profile.artifact, profile.name,
                error.message);
  } else if (result != CUGEO_PROJ_SUCCESS) {
    fail("prepare runtime PROJ probe", error.message);
  }
  profile_probes().push_back({&profile, result == CUGEO_PROJ_SUCCESS});
  return result == CUGEO_PROJ_SUCCESS;
}

// The number of probed profiles the runtime PROJ cannot run.
inline size_t untested_profile_count() {
  size_t count = 0;
  for (const ProfileProbe& probe : profile_probes()) {
    if (!probe.supported) ++count;
  }
  return count;
}

// Prints the UNTESTED summary line when any probed profile could not run.
inline void report_untested_profiles() {
  const size_t count = untested_profile_count();
  if (count)
    std::printf("UNTESTED: %zu grouped projection profiles require a newer "
                "runtime PROJ\n",
                count);
}

inline Rows forward_rows(const Profile& profile) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  return Rows{{profile.geographic[0], profile.geographic[2], nan, 123.0,
               profile.geographic[4]},
              {profile.geographic[1], profile.geographic[3], 0.0, 456.0,
               profile.geographic[5]},
              static_cast<uint8_t>((1u << 3) | (1u << 4) | (1u << 5) |
                                   (1u << 7))};
}

inline Result host_oracle(const Profile& profile, cugeo_proj_plan* plan, const Rows& rows,
                          cugeo_proj_error* error) {
  Result result{};
  result.validity = 0x5a;
  cugeo_proj_bitmap input{sizeof(cugeo_proj_bitmap), 0,
                       const_cast<uint8_t*>(&rows.validity), 1,
                       kValidityBitOffset, kRows};
  cugeo_proj_bitmap output{sizeof(cugeo_proj_bitmap), 0, &result.validity, 1,
                        kValidityBitOffset, kRows};
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = buffer(const_cast<double*>(rows.x.data()), sizeof(rows.x), 0,
                sizeof(double), kRows);
  io.y = buffer(const_cast<double*>(rows.y.data()), sizeof(rows.y), 0,
                sizeof(double), kRows);
  io.out_x = buffer(result.x.data(), sizeof(result.x), 0, sizeof(double), kRows);
  io.out_y = buffer(result.y.data(), sizeof(result.y), 0, sizeof(double), kRows);
  io.input_validity = &input;
  io.output_validity = &output;
  io.status = statuses(result.status.data(), result.status.size(), 0, 1, kRows);
  check(cugeo_proj_transform_host(plan, &io, 0, 0, nullptr,  error), *error,
        "independent PROJ host oracle");
  const uint8_t expected_status[kRows] = {
      CUGEO_PROJ_ROW_OK, CUGEO_PROJ_ROW_OK, CUGEO_PROJ_ROW_INVALID_INPUT,
      CUGEO_PROJ_ROW_NULL_INPUT, CUGEO_PROJ_ROW_OK};
  for (size_t row = 0; row < kRows; ++row) {
    if (result.status[row] != expected_status[row])
      fail("independent PROJ host oracle", "unexpected seed status");
  }
  return result;
}

inline Rows inverse_rows(const Result& projected) {
  return Rows{projected.x, projected.y, projected.validity};
}

inline double error_metres(double got_x, double got_y, double expected_x,
                           double expected_y, bool inverse) {
  if (!inverse) return std::hypot(got_x - expected_x, got_y - expected_y);
  const double latitude = expected_y * kPi / 180.0;
  const double delta_lon =
      std::remainder(got_x - expected_x, 360.0) * std::cos(latitude);
  return kEarthRadius * kPi / 180.0 *
         std::hypot(delta_lon, got_y - expected_y);
}

inline double projected_unit_to_metre(const Profile& profile) {
  return std::strcmp(profile.name, "lcc-1sp-north-international-foot") == 0
             ? 0.3048
             : 1.0;
}

inline void compare(const Profile& profile, const Result& expected,
                    const std::array<Pair, kRows>& got,
                    const std::array<StatusSlot, kRows>& status, uint8_t validity,
                    bool inverse, const char* layout) {
  if (validity != expected.validity)
    fail(layout, "output validity bitmap differs from PROJ oracle");
  for (size_t row = 0; row < kRows; ++row) {
    if (status[row].value != expected.status[row]) {
      std::fprintf(stderr,
                   "%s/%s %s %s row %zu status %u != PROJ %u\n",
                   profile.artifact, profile.name, layout,
                   inverse ? "inverse" : "forward", row,
                   static_cast<unsigned>(status[row].value),
                   static_cast<unsigned>(expected.status[row]));
      std::exit(1);
    }
    if (status[row].guard[0] != 0xa1 || status[row].guard[1] != 0xb2 ||
        status[row].guard[2] != 0xc3 || got[row].guard != 7654321.0)
      fail(layout, "strided padding was modified");
    if (expected.status[row] != CUGEO_PROJ_ROW_OK) {
      if (!std::isnan(got[row].x) || !std::isnan(got[row].y))
        fail(layout, "failed row did not produce two NaNs");
      continue;
    }
    double distance = error_metres(got[row].x, got[row].y, expected.x[row],
                                   expected.y[row], inverse);
    if (!inverse) distance *= projected_unit_to_metre(profile);
    if (!(distance <= kToleranceMetres)) {
      std::fprintf(stderr,
                   "%s/%s %s %s row %zu error %.17g metres; got "
                   "(%.17g, %.17g), PROJ (%.17g, %.17g)\n",
                   profile.artifact, profile.name, layout,
                   inverse ? "inverse" : "forward", row, distance, got[row].x,
                   got[row].y, expected.x[row], expected.y[row]);
      std::exit(2);
    }
  }
}

inline Result run_strided(const Profile& profile, cugeo_proj_plan* plan, const Rows& rows,
                          const Result& expected, bool inverse, bool in_place,
                          CUcontext context, cudaStream_t stream,
                          cugeo_proj_error* error) {
  std::array<Pair, kRows> host_input{}, host_output{};
  std::array<StatusSlot, kRows> host_status{};
  for (size_t row = 0; row < kRows; ++row) {
    host_input[row] = Pair{rows.x[row], rows.y[row], 7654321.0};
    host_output[row] = Pair{-999, -999, 7654321.0};
    host_status[row] = StatusSlot{0xcc, {0xa1, 0xb2, 0xc3}};
  }
  uint8_t host_output_validity = 0x5a;
  Pair *device_input = nullptr, *device_output = nullptr;
  StatusSlot* device_status = nullptr;
  uint8_t *device_input_validity = nullptr, *device_output_validity = nullptr;
  check_cuda(cudaMalloc(&device_input, sizeof(host_input)),
             "cudaMalloc strided input");
  if (in_place) {
    device_output = device_input;
  } else {
    check_cuda(cudaMalloc(&device_output, sizeof(host_output)),
               "cudaMalloc strided output");
    check_cuda(cudaMemcpyAsync(device_output, host_output.data(),
                               sizeof(host_output), cudaMemcpyHostToDevice,
                               stream),
               "copy strided output");
  }
  check_cuda(cudaMalloc(&device_status, sizeof(host_status)),
             "cudaMalloc strided status");
  check_cuda(cudaMalloc(&device_input_validity, 1),
             "cudaMalloc input validity");
  check_cuda(cudaMalloc(&device_output_validity, 4),
             "cudaMalloc output validity");
  check_cuda(cudaMemsetAsync(device_output_validity, 0, 4, stream),
             "clear output validity words");
  check_cuda(cudaMemcpyAsync(device_input, host_input.data(),
                             sizeof(host_input), cudaMemcpyHostToDevice, stream),
             "copy strided input");
  check_cuda(cudaMemcpyAsync(device_status, host_status.data(),
                             sizeof(host_status), cudaMemcpyHostToDevice, stream),
             "copy strided status");
  check_cuda(cudaMemcpyAsync(device_input_validity, &rows.validity, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy input validity");
  check_cuda(cudaMemcpyAsync(device_output_validity, &host_output_validity, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy output validity");

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, error),
        *error, "prepare strided plan");
  check(cugeo_proj_workspace_create_for_count(prepared, kRows, 0, 0, nullptr,  &workspace,
                                                     error),
        *error, "create strided workspace");
  cugeo_proj_bitmap input_bitmap{sizeof(cugeo_proj_bitmap), 0, device_input_validity,
                              1, kValidityBitOffset, kRows};
  cugeo_proj_bitmap output_bitmap{sizeof(cugeo_proj_bitmap), 0,
                               device_output_validity, 4, kValidityBitOffset,
                               kRows};
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = buffer(device_input, sizeof(host_input), offsetof(Pair, x),
                sizeof(Pair), kRows);
  io.y = buffer(device_input, sizeof(host_input), offsetof(Pair, y),
                sizeof(Pair), kRows);
  io.out_x = buffer(device_output, sizeof(host_output), offsetof(Pair, x),
                    sizeof(Pair), kRows);
  io.out_y = buffer(device_output, sizeof(host_output), offsetof(Pair, y),
                    sizeof(Pair), kRows);
  io.input_validity = &input_bitmap;
  io.output_validity = &output_bitmap;
  io.status = statuses(reinterpret_cast<uint8_t*>(device_status),
                       sizeof(host_status), offsetof(StatusSlot, value),
                       sizeof(StatusSlot), kRows);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution, error),
        *error, in_place ? "enqueue exact in-place" : "enqueue strided AoS");
  check(cugeo_proj_execution_wait(execution, error), *error,
        "wait strided execution");
  cugeo_proj_execution_release(execution);
  check_cuda(cudaMemcpy(host_output.data(), device_output, sizeof(host_output),
                        cudaMemcpyDeviceToHost),
             "read strided output");
  check_cuda(cudaMemcpy(host_status.data(), device_status, sizeof(host_status),
                        cudaMemcpyDeviceToHost),
             "read strided status");
  check_cuda(cudaMemcpy(&host_output_validity, device_output_validity, 1,
                        cudaMemcpyDeviceToHost),
             "read output validity");
  compare(profile, expected, host_output, host_status, host_output_validity,
          inverse, in_place ? "exact in-place" : "strided AoS");

  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  check_cuda(cudaFree(device_input), "cudaFree strided input");
  if (!in_place)
    check_cuda(cudaFree(device_output), "cudaFree strided output");
  check_cuda(cudaFree(device_status), "cudaFree strided status");
  check_cuda(cudaFree(device_input_validity),
             "cudaFree input validity");
  check_cuda(cudaFree(device_output_validity),
             "cudaFree output validity");
  Result result{};
  result.validity = host_output_validity;
  for (size_t row = 0; row < kRows; ++row) {
    result.x[row] = host_output[row].x;
    result.y[row] = host_output[row].y;
    result.status[row] = host_status[row].value;
  }
  return result;
}

}  // namespace cugeo_proj_test
